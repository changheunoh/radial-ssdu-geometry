"""Build a compact, immutable slice cache from fastMRI Breast raw HDF5."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np

from trajectory_ssdu.data import (
    DEFAULT_EXCLUDED_SUBJECTS,
    _integer_attr,
    _kz_fft_weights,
    eligible_files,
    find_breast_files,
    is_supported_kspace_shape,
    load_slices_all_spokes,
)


DEFAULT_SLICES = tuple(range(48, 145, 8))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="*")
    parser.add_argument("--segments", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--slices", type=int, nargs="+", default=DEFAULT_SLICES)
    parser.add_argument("--readout-crop", type=int, default=320)
    parser.add_argument("--virtual-coils", type=int, default=8)
    parser.add_argument("--spoke-chunk", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def coil_compression_basis(reference: np.ndarray, rank: int) -> tuple[np.ndarray, float]:
    """Estimate one fixed virtual-coil basis from one physical slice."""
    coils = reference.shape[0]
    if not 1 <= rank <= coils:
        raise ValueError("virtual coil rank exceeds acquired coils")
    flattened = reference.reshape(coils, -1)
    covariance = flattened @ flattened.conj().T
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    basis = eigenvectors[:, order[:rank]].conj().T.astype(np.complex64)
    retained = float(
        np.sum(np.maximum(eigenvalues[order[:rank]], 0.0))
        / max(float(np.sum(np.maximum(eigenvalues, 0.0))), 1e-12)
    )
    return basis, retained


def coil_compress(
    kspace: np.ndarray, rank: int, reference_slice: int
) -> tuple[np.ndarray, float]:
    """Use one fixed coil basis for every slice and spoke in one file."""
    basis, retained = coil_compression_basis(kspace[reference_slice], rank)
    compressed = np.einsum("vc,scpr->svpr", basis, kspace, optimize=True)
    return compressed.astype(np.complex64, copy=False), retained


def write_streaming_cache(
    source: Path,
    destination: Path,
    slice_indices: tuple[int, ...],
    readout_crop: int,
    basis: np.ndarray,
    spoke_chunk: int,
    subject: int,
    segment: int,
    retained: float,
) -> list[int]:
    """Project kz and coil-compress directly into HDF5 without a volume buffer."""
    with h5py.File(source, "r") as source_handle, h5py.File(destination, "w") as output_handle:
        source_dataset = source_handle["kspace"]
        if not is_supported_kspace_shape(tuple(source_dataset.shape)):
            raise ValueError(f"unexpected kspace shape: {source_dataset.shape}")
        readout_start = (source_dataset.shape[2] - readout_crop) // 2
        readout = slice(readout_start, readout_start + readout_crop)
        center_partition = _integer_attr(
            source_dataset.attrs.get("centerPartition", 32)
        )
        images_per_slab = _integer_attr(
            source_dataset.attrs.get("imagesPerSlab", 192)
        )
        weights = _kz_fft_weights(
            partitions=source_dataset.shape[4],
            slice_indices=slice_indices,
            images_per_slab=images_per_slab,
            center_partition=center_partition,
        )
        shape = [len(slice_indices), basis.shape[0], source_dataset.shape[1], readout_crop]
        output = output_handle.create_dataset(
            "kspace",
            shape=shape,
            dtype=np.complex64,
            chunks=(1, basis.shape[0], 72, readout_crop),
        )
        output.attrs["axes"] = "slice,virtual_coil,spoke,readout"
        output_handle.attrs["subject"] = subject
        output_handle.attrs["segment"] = segment
        output_handle.attrs["slice_indices"] = np.asarray(slice_indices, dtype=np.int16)
        output_handle.attrs["source_file"] = source.name
        output_handle.attrs["source_bytes"] = source.stat().st_size
        output_handle.attrs["virtual_coil_energy_retained"] = retained
        output_handle.attrs["readout_crop"] = readout_crop
        for first in range(0, source_dataset.shape[1], spoke_chunk):
            stop = min(first + spoke_chunk, source_dataset.shape[1])
            real = np.asarray(
                source_dataset[0, first:stop, readout, :, :], dtype=np.float32
            )
            imaginary = np.asarray(
                source_dataset[1, first:stop, readout, :, :], dtype=np.float32
            )
            acquired = np.transpose(real + 1j * imaginary, (3, 2, 0, 1))
            projected = np.tensordot(weights, acquired, axes=(1, 0))
            compressed = np.einsum("vc,scpr->svpr", basis, projected, optimize=True)
            output[:, :, first:stop, :] = compressed.astype(np.complex64, copy=False)
            del real, imaginary, acquired, projected, compressed
        output_handle.flush()
    return shape


def validate_cache(path: Path, expected_shape: list[int]) -> None:
    with h5py.File(path, "r") as handle:
        if list(handle["kspace"].shape) != expected_shape:
            raise ValueError(f"cache shape mismatch: {path}")
        if str(handle["kspace"].dtype) != "complex64":
            raise ValueError(f"cache dtype mismatch: {path}")
        first = handle["kspace"][0, 0, 0, 0]
        last = handle["kspace"][-1, -1, -1, -1]
        if not np.isfinite(first) or not np.isfinite(last):
            raise ValueError(f"cache edge read is not finite: {path}")


def main() -> None:
    args = parse_args()
    requested_subjects = None if args.subjects is None else set(args.subjects)
    requested_segments = set(args.segments)
    candidates = eligible_files(find_breast_files(args.data_root))
    candidates = [
        item
        for item in candidates
        if item.segment in requested_segments
        and (requested_subjects is None or item.subject in requested_subjects)
    ]
    if not candidates:
        raise SystemExit("no eligible source files matched the requested cohort")

    args.cache_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in candidates:
        output = args.cache_root / (
            f"fastMRI_breast_{item.subject:03d}_{item.segment}.cache.h5"
        )
        started = time.perf_counter()
        if output.exists() and not args.overwrite:
            status = "reused"
            with h5py.File(output, "r") as handle:
                retained = float(handle.attrs["virtual_coil_energy_retained"])
                shape = list(handle["kspace"].shape)
        else:
            reference_slice = min(args.slices, key=lambda value: abs(value - 96))
            reference = load_slices_all_spokes(
                item.path,
                (reference_slice,),
                readout_crop=args.readout_crop,
                spoke_chunk=args.spoke_chunk,
            )[0]
            basis, retained = coil_compression_basis(reference, args.virtual_coils)
            del reference
            gc.collect()
            temporary = output.with_suffix(output.suffix + ".partial")
            if temporary.exists():
                temporary.unlink()
            shape = write_streaming_cache(
                item.path,
                temporary,
                tuple(args.slices),
                args.readout_crop,
                basis,
                args.spoke_chunk,
                item.subject,
                item.segment,
                retained,
            )
            os.replace(temporary, output)
            status = "created"
            del basis
            gc.collect()
        validate_cache(output, shape)
        rows.append(
            {
                "subject": item.subject,
                "segment": item.segment,
                "source": str(item.path),
                "cache": str(output),
                "cache_bytes": output.stat().st_size,
                "shape": shape,
                "virtual_coil_energy_retained": retained,
                "status": status,
                "elapsed_seconds": time.perf_counter() - started,
                "valid": True,
            }
        )
        print(json.dumps(rows[-1]))

    result = {
        "scope": "learned SSDU compact cache; raw files remain unchanged",
        "config": {
            "data_root": str(args.data_root),
            "cache_root": str(args.cache_root),
            "subjects": sorted(requested_subjects) if requested_subjects else None,
            "segments": sorted(requested_segments),
            "slices": list(args.slices),
            "readout_crop": args.readout_crop,
            "base_resolution": args.readout_crop // 2,
            "virtual_coils": args.virtual_coils,
            "excluded_subjects": sorted(DEFAULT_EXCLUDED_SUBJECTS),
        },
        "file_count": len(rows),
        "total_cache_bytes": sum(row["cache_bytes"] for row in rows),
        "rows": rows,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
