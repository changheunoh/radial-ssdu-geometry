"""Train the small non-Cartesian SSDU model on compact fastMRI Breast cache."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import random
import time

import h5py
import numpy as np
import torch

from trajectory_ssdu.model import SmallUnrolledSSDU
from trajectory_ssdu.trajectory import official_trajectory
from trajectory_ssdu.partitions import make_frame_partition, spoke_angles
from trajectory_ssdu.operators import (
    estimate_low_frequency_smaps,
    normalized_l1_l2_loss,
    trajectory_to_radians,
)


METHODS = (
    "random",
    "angular_stratified",
    "golden_interleaved",
    "temporal_angular_balanced",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument(
        "--split", choices=["train", "validation", "test"], default="train"
    )
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=10000)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--loss-fraction", type=float, default=0.2)
    parser.add_argument("--spokes-per-frame", type=int, nargs="+", default=[24, 36, 72])
    parser.add_argument("--cascades", type=int, default=3)
    parser.add_argument("--regularizer-channels", type=int, default=32)
    parser.add_argument("--regularizer-layers", type=int, default=5)
    parser.add_argument("--calibration-fraction", type=float, default=0.15)
    parser.add_argument("--map-cache-size", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--fixed-sample", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def stable_partition_seed(
    run_seed: int, subject: int, segment: int, slice_index: int, start_spoke: int
) -> int:
    payload = f"{run_seed}:{subject}:{segment}:{slice_index}:{start_spoke}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def discover_cache_files(root: Path, subjects: set[int] | None) -> list[Path]:
    paths = sorted(root.glob("fastMRI_breast_???_?.cache.h5"))
    if subjects is not None:
        paths = [
            path
            for path in paths
            if int(path.name.split("_")[2]) in subjects
        ]
    if not paths:
        raise SystemExit("no cache files matched the requested subjects")
    return paths


def read_cache_metadata(path: Path) -> dict:
    with h5py.File(path, "r") as handle:
        return {
            "path": path,
            "subject": int(handle.attrs["subject"]),
            "segment": int(handle.attrs["segment"]),
            "slice_indices": [int(value) for value in handle.attrs["slice_indices"]],
            "shape": tuple(int(value) for value in handle["kspace"].shape),
        }


def read_cache_slice(metadata: dict, slice_position: int) -> np.ndarray:
    with h5py.File(metadata["path"], "r") as handle:
        return np.asarray(handle["kspace"][slice_position], dtype=np.complex64)


class SensitivityMapCache:
    def __init__(self, maximum: int) -> None:
        self.maximum = maximum
        self.values: OrderedDict[tuple[str, int], torch.Tensor] = OrderedDict()

    def get(self, key: tuple[str, int]) -> torch.Tensor | None:
        value = self.values.pop(key, None)
        if value is not None:
            self.values[key] = value
        return value

    def put(self, key: tuple[str, int], value: torch.Tensor) -> None:
        if self.maximum < 1:
            return
        self.values[key] = value.detach()
        while len(self.values) > self.maximum:
            self.values.popitem(last=False)


def normalized_dc_residual(
    model: SmallUnrolledSSDU,
    image: torch.Tensor,
    kspace: torch.Tensor,
    trajectory: torch.Tensor,
    maps: torch.Tensor,
) -> float:
    prediction = model.predict_kspace(image, trajectory, maps)
    return float(
        torch.linalg.vector_norm(prediction - kspace)
        / torch.linalg.vector_norm(kspace).clamp_min(1e-8)
    )


def main() -> None:
    args = parse_args()
    if args.updates < 1:
        raise SystemExit("updates must be positive")
    if any(288 % value for value in args.spokes_per_frame):
        raise SystemExit("each spokes-per-frame condition must divide 288")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(device)

    if args.subjects is not None and args.split_manifest is not None:
        raise SystemExit("choose either --subjects or --split-manifest")
    selected_subjects = None if args.subjects is None else set(args.subjects)
    split_assignment_sha256 = None
    if args.split_manifest is not None:
        split_payload = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        selected_subjects = set(int(value) for value in split_payload[args.split])
        split_assignment_sha256 = split_payload.get("assignment_sha256")
    files = discover_cache_files(args.cache_root, selected_subjects)
    metadata = [read_cache_metadata(path) for path in files]
    shapes = {item["shape"] for item in metadata}
    if len(shapes) != 1:
        raise SystemExit(f"cache shapes differ: {sorted(shapes)}")
    slices, coils, total_spokes, readout = next(iter(shapes))
    if total_spokes != 288 or readout % 2:
        raise SystemExit("cache does not contain 288 spokes and an even readout")
    base_resolution = readout // 2

    model = SmallUnrolledSSDU(
        base_resolution=base_resolution,
        cascades=args.cascades,
        regularizer_channels=args.regularizer_channels,
        regularizer_layers=args.regularizer_layers,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    angles = spoke_angles(288)
    full_trajectory = trajectory_to_radians(
        official_trajectory(288, base_resolution), base_resolution, device=device
    )
    radius = torch.linalg.vector_norm(full_trajectory, dim=0)
    calibration = radius <= args.calibration_fraction * radius.max()
    map_cache = SensitivityMapCache(args.map_cache_size)
    rng = np.random.default_rng(args.seed)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    def choose_sample() -> tuple[dict, int, int, int]:
        if args.fixed_sample:
            return metadata[0], slices // 2, max(args.spokes_per_frame), 0
        item = metadata[int(rng.integers(len(metadata)))]
        slice_position = int(rng.integers(slices))
        frame_size = int(rng.choice(args.spokes_per_frame))
        frame = int(rng.integers(288 // frame_size))
        return item, slice_position, frame_size, frame * frame_size

    def prepare_sample(item: dict, slice_position: int, frame_size: int, start: int):
        cached = read_cache_slice(item, slice_position)
        scale = float(np.sqrt(np.mean(np.abs(cached) ** 2)))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("invalid kspace normalization scale")
        all_kspace = torch.from_numpy(cached / scale).to(device)[None]
        map_key = (str(item["path"]), slice_position)
        maps = map_cache.get(map_key)
        if maps is None:
            calibration_kspace = all_kspace.flatten(start_dim=2)[..., calibration]
            maps = estimate_low_frequency_smaps(
                model.operator,
                calibration_kspace,
                full_trajectory[:, calibration],
                calibration_fraction=1.0,
            )
            map_cache.put(map_key, maps)

        stop = start + frame_size
        frame_kspace = all_kspace[:, :, start:stop].flatten(start_dim=2)
        frame_trajectory = trajectory_to_radians(
            official_trajectory(
                frame_size, base_resolution, start_spoke=start
            ),
            base_resolution,
            device=device,
        )
        physical_slice = item["slice_indices"][slice_position]
        partition_seed = stable_partition_seed(
            args.seed,
            item["subject"],
            item["segment"],
            physical_slice,
            start,
        )
        split = make_frame_partition(
            args.method,
            angles,
            start,
            frame_size,
            args.loss_fraction,
            partition_seed,
        )
        theta = torch.from_numpy(np.repeat(split.theta, readout)).to(device)
        loss = torch.from_numpy(np.repeat(split.loss, readout)).to(device)
        return {
            "theta_kspace": frame_kspace[..., theta],
            "theta_trajectory": frame_trajectory[:, theta],
            "loss_kspace": frame_kspace[..., loss],
            "loss_trajectory": frame_trajectory[:, loss],
            "maps": maps,
            "subject": item["subject"],
            "segment": item["segment"],
            "slice": physical_slice,
            "spokes_per_frame": frame_size,
            "start_spoke": start,
            "theta_spokes": int(split.theta.sum()),
            "loss_spokes": int(split.loss.sum()),
        }

    fixed_descriptor = choose_sample() if args.fixed_sample else None

    @torch.no_grad()
    def evaluate(descriptor) -> dict:
        sample = prepare_sample(*descriptor)
        image = model(
            sample["theta_kspace"], sample["theta_trajectory"], sample["maps"]
        )
        prediction = model.predict_kspace(
            image, sample["loss_trajectory"], sample["maps"]
        )
        return {
            "loss": float(normalized_l1_l2_loss(prediction, sample["loss_kspace"])),
            "theta_dc_residual": normalized_dc_residual(
                model,
                image,
                sample["theta_kspace"],
                sample["theta_trajectory"],
                sample["maps"],
            ),
            **{
                key: sample[key]
                for key in (
                    "subject",
                    "segment",
                    "slice",
                    "spokes_per_frame",
                    "start_spoke",
                    "theta_spokes",
                    "loss_spokes",
                )
            },
        }

    model.eval()
    initial = evaluate(fixed_descriptor or choose_sample())
    model.train()
    history = []
    started = time.perf_counter()
    for update in range(1, args.updates + 1):
        descriptor = fixed_descriptor or choose_sample()
        sample = prepare_sample(*descriptor)
        optimizer.zero_grad(set_to_none=True)
        image = model(
            sample["theta_kspace"], sample["theta_trajectory"], sample["maps"]
        )
        prediction = model.predict_kspace(
            image, sample["loss_trajectory"], sample["maps"]
        )
        objective = normalized_l1_l2_loss(prediction, sample["loss_kspace"])
        if not torch.isfinite(objective):
            raise RuntimeError(f"nonfinite objective at update {update}")
        objective.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        if update == 1 or update % args.log_every == 0 or update == args.updates:
            row = {
                "update": update,
                "loss": float(objective.detach()),
                "gradient_norm": gradient_norm,
                "subject": sample["subject"],
                "segment": sample["segment"],
                "slice": sample["slice"],
                "spokes_per_frame": sample["spokes_per_frame"],
            }
            history.append(row)
            print(json.dumps(row))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    model.eval()
    final = evaluate(fixed_descriptor or choose_sample())
    peak_bytes = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    result = {
        "scope": "learned non-Cartesian SSDU training",
        "config": {
            "cache_root": str(args.cache_root),
            "subjects": args.subjects,
            "split_manifest": (
                str(args.split_manifest) if args.split_manifest is not None else None
            ),
            "split": args.split if args.split_manifest is not None else None,
            "split_assignment_sha256": split_assignment_sha256,
            "selected_subject_count": (
                len(selected_subjects) if selected_subjects is not None else None
            ),
            "method": args.method,
            "seed": args.seed,
            "updates": args.updates,
            "learning_rate": args.learning_rate,
            "loss_fraction": args.loss_fraction,
            "spokes_per_frame": args.spokes_per_frame,
            "base_resolution": base_resolution,
            "virtual_coils": coils,
            "cascades": args.cascades,
            "regularizer_channels": args.regularizer_channels,
            "regularizer_layers": args.regularizer_layers,
            "calibration_fraction": args.calibration_fraction,
            "fixed_sample": args.fixed_sample,
        },
        "environment": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "torchkbnufft": __import__("torchkbnufft").__version__,
        },
        "cache_file_count": len(metadata),
        "parameter_count": parameter_count,
        "initial": initial,
        "final": final,
        "loss_change": final["loss"] - initial["loss"],
        "dc_residual_change": final["theta_dc_residual"] - initial["theta_dc_residual"],
        "elapsed_seconds": elapsed,
        "updates_per_second": args.updates / elapsed,
        "peak_cuda_bytes": peak_bytes,
        "history": history,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "result": result,
        },
        args.checkpoint,
    )
    print(json.dumps({key: result[key] for key in ("initial", "final", "peak_cuda_bytes", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
