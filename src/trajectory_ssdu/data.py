"""Minimal fastMRI Breast HDF5 access for trajectory-SSDU experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from collections.abc import Collection

import numpy as np


FILE_PATTERN = re.compile(r"fastMRI_breast_(\d{3})_([12])\.h5$")
EXPECTED_FILE_BYTES = 4_545_583_104
VALID_FILE_BYTES = frozenset({4_545_583_104, 4_875_884_544, 5_253_371_904})
EXPECTED_KSPACE_SHAPE = (2, 288, 640, 16, 83)
EXPECTED_KSPACE_PREFIX = (2, 288, 640, 16)
VALID_KZ_PARTITIONS = frozenset({83, 90, 98})
EXPECTED_TEMPTV_SHAPE = (192, 4, 320, 320)
DEFAULT_EXCLUDED_SUBJECTS = frozenset({70, 237, 272})


@dataclass(frozen=True)
class BreastFile:
    path: Path
    subject: int
    segment: int


def parse_breast_file(path: Path) -> BreastFile | None:
    match = FILE_PATTERN.search(path.name)
    if match is None:
        return None
    return BreastFile(path=path, subject=int(match.group(1)), segment=int(match.group(2)))


def find_breast_files(root: Path) -> list[BreastFile]:
    files = []
    for path in root.rglob("fastMRI_breast_*.h5"):
        parsed = parse_breast_file(path)
        if parsed is not None:
            files.append(parsed)
    return sorted(files, key=lambda item: (item.subject, item.segment, str(item.path)))


def eligible_files(
    files: list[BreastFile],
    excluded_subjects: frozenset[int] = DEFAULT_EXCLUDED_SUBJECTS,
    expected_bytes: int | Collection[int] | None = VALID_FILE_BYTES,
) -> list[BreastFile]:
    """Return complete files while enforcing subject-level exclusions."""
    if expected_bytes is None:
        allowed_sizes = None
    elif isinstance(expected_bytes, int):
        allowed_sizes = {expected_bytes}
    else:
        allowed_sizes = set(expected_bytes)
    return [
        item
        for item in files
        if item.subject not in excluded_subjects
        and (allowed_sizes is None or item.path.stat().st_size in allowed_sizes)
    ]


def is_supported_kspace_shape(shape: tuple[int, ...]) -> bool:
    return (
        len(shape) == 5
        and tuple(shape[:4]) == EXPECTED_KSPACE_PREFIX
        and shape[4] in VALID_KZ_PARTITIONS
    )


def inspect_h5(item: BreastFile) -> dict:
    """Inspect metadata without materializing either large dataset."""
    import h5py

    result = {
        "path": str(item.path),
        "subject": item.subject,
        "segment": item.segment,
        "bytes": item.path.stat().st_size,
    }
    with h5py.File(item.path, "r") as handle:
        result["datasets"] = {
            name: {
                "shape": list(handle[name].shape),
                "dtype": str(handle[name].dtype),
                "attrs": {
                    str(key): _json_value(value)
                    for key, value in handle[name].attrs.items()
                },
            }
            for name in handle.keys()
        }
    return result


def load_frame_slice(
    path: Path,
    frame: int,
    slice_index: int,
    spokes_per_frame: int = 72,
    readout_crop: int | None = 320,
    center_partition: int | None = None,
    images_per_slab: int | None = None,
) -> np.ndarray:
    """Load one physical slice and temporal frame without reading a full H5.

    Returns complex k-space with shape ``(coil, spoke, readout)``. The kz
    zero-fill and centered orthonormal FFT follow the official reconstruction
    demo. A central readout crop is allowed for a low-resolution smoke test.
    """
    import h5py

    with h5py.File(path, "r") as handle:
        dataset = handle["kspace"]
        if not is_supported_kspace_shape(tuple(dataset.shape)):
            raise ValueError(f"unexpected kspace shape: {dataset.shape}")

        first = frame * spokes_per_frame
        stop = first + spokes_per_frame
        if first < 0 or stop > dataset.shape[1]:
            raise IndexError("frame is outside the acquired spoke range")

        if readout_crop is None:
            readout = slice(None)
        else:
            if readout_crop < 2 or readout_crop > dataset.shape[2]:
                raise ValueError("invalid readout_crop")
            start = (dataset.shape[2] - readout_crop) // 2
            readout = slice(start, start + readout_crop)

        real = np.asarray(dataset[0, first:stop, readout, :, :], dtype=np.float32)
        imaginary = np.asarray(
            dataset[1, first:stop, readout, :, :], dtype=np.float32
        )
        attrs = dataset.attrs
        if center_partition is None:
            center_partition = _integer_attr(attrs.get("centerPartition", 32))
        if images_per_slab is None:
            images_per_slab = _integer_attr(attrs.get("imagesPerSlab", 192))

    acquired = real + 1j * imaginary
    acquired = np.transpose(acquired, (3, 2, 0, 1))
    return _kz_fft_slice(
        acquired,
        slice_index=slice_index,
        images_per_slab=images_per_slab,
        center_partition=center_partition,
    )


def load_slices_all_spokes(
    path: Path,
    slice_indices: Collection[int],
    readout_crop: int = 320,
    center_partition: int | None = None,
    images_per_slab: int | None = None,
    spoke_chunk: int = 8,
) -> np.ndarray:
    """Stream one HDF5 pass into selected physical slices.

    Returns complex64 k-space with shape ``(slice, coil, spoke, readout)``.
    Disk reads are independent of the number of requested slices, while peak
    working memory is bounded by ``spoke_chunk`` plus the compact output.
    """
    import h5py

    selected = tuple(int(value) for value in slice_indices)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("slice_indices must be nonempty and unique")
    if spoke_chunk < 1:
        raise ValueError("spoke_chunk must be positive")

    with h5py.File(path, "r") as handle:
        dataset = handle["kspace"]
        if not is_supported_kspace_shape(tuple(dataset.shape)):
            raise ValueError(f"unexpected kspace shape: {dataset.shape}")
        if readout_crop < 2 or readout_crop > dataset.shape[2]:
            raise ValueError("invalid readout_crop")
        readout_start = (dataset.shape[2] - readout_crop) // 2
        readout = slice(readout_start, readout_start + readout_crop)
        attrs = dataset.attrs
        if center_partition is None:
            center_partition = _integer_attr(attrs.get("centerPartition", 32))
        if images_per_slab is None:
            images_per_slab = _integer_attr(attrs.get("imagesPerSlab", 192))
        weights = _kz_fft_weights(
            partitions=dataset.shape[4],
            slice_indices=selected,
            images_per_slab=images_per_slab,
            center_partition=center_partition,
        )
        output = np.empty(
            (len(selected), dataset.shape[3], dataset.shape[1], readout_crop),
            dtype=np.complex64,
        )
        for first in range(0, dataset.shape[1], spoke_chunk):
            stop = min(first + spoke_chunk, dataset.shape[1])
            real = np.asarray(
                dataset[0, first:stop, readout, :, :], dtype=np.float32
            )
            imaginary = np.asarray(
                dataset[1, first:stop, readout, :, :], dtype=np.float32
            )
            acquired = np.transpose(real + 1j * imaginary, (3, 2, 0, 1))
            projected = np.tensordot(weights, acquired, axes=(1, 0))
            output[:, :, first:stop, :] = projected.astype(np.complex64, copy=False)
    return output


def _kz_fft_slice(
    acquired: np.ndarray,
    slice_index: int,
    images_per_slab: int,
    center_partition: int,
) -> np.ndarray:
    """Evaluate one output slice of the official centered orthonormal kz FFT."""
    weights = _kz_fft_weights(
        partitions=acquired.shape[0],
        slice_indices=(slice_index,),
        images_per_slab=images_per_slab,
        center_partition=center_partition,
    )[0]
    return np.tensordot(weights, acquired, axes=(0, 0)).astype(
        np.complex64, copy=False
    )


def _kz_fft_weights(
    partitions: int,
    slice_indices: Collection[int],
    images_per_slab: int,
    center_partition: int,
) -> np.ndarray:
    """Rows of the exact centered orthonormal kz FFT needed by the loader."""
    shift = images_per_slab // 2 - center_partition
    if shift < 0 or shift + partitions > images_per_slab:
        raise ValueError("invalid kz zero-fill placement")
    selected = np.asarray(tuple(slice_indices), dtype=np.int64)
    if np.any(selected < 0) or np.any(selected >= images_per_slab):
        raise IndexError("slice index is outside images_per_slab")

    basis = np.zeros((images_per_slab, partitions), dtype=np.complex64)
    partition_indices = np.arange(partitions)
    basis[shift + partition_indices, partition_indices] = 1.0
    transform = np.fft.fftshift(
        np.fft.fft(
            np.fft.ifftshift(basis, axes=0), axis=0, norm="ortho"
        ),
        axes=0,
    )
    return transform[selected].astype(np.complex64, copy=False)


def _integer_attr(value) -> int:
    if isinstance(value, bytes):
        value = value.decode("ascii")
    return int(value)


def _json_value(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value
