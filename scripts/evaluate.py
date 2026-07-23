"""Common-mask measured-k-space evaluation for learned radial SSDU models."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import time

import h5py
import numpy as np
import torch

from trajectory_ssdu.metrics import kspace_metrics
from trajectory_ssdu.model import SmallUnrolledSSDU
from trajectory_ssdu.trajectory import official_trajectory
from trajectory_ssdu.partitions import make_frame_partition, spoke_angles
from trajectory_ssdu.operators import (
    estimate_low_frequency_smaps,
    trajectory_to_radians,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument(
        "--split", choices=["train", "validation", "test"], default="test"
    )
    parser.add_argument("--spokes-per-frame", type=int, nargs="+", default=[24, 36, 72])
    parser.add_argument(
        "--evaluation-methods",
        nargs="+",
        default=["random", "temporal_angular_balanced"],
    )
    parser.add_argument("--evaluation-seeds", type=int, nargs="+", default=[91001])
    parser.add_argument(
        "--slice-positions", type=int, nargs="*", default=[0, 2, 4, 6, 8, 10, 12]
    )
    parser.add_argument("--frames-per-condition", type=int)
    parser.add_argument("--calibration-fraction", type=float, default=0.15)
    parser.add_argument("--map-cache-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def stable_evaluation_seed(
    seed: int, subject: int, segment: int, slice_index: int, start_spoke: int
) -> int:
    payload = f"eval:{seed}:{subject}:{segment}:{slice_index}:{start_spoke}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if (args.subjects is None) == (args.split_manifest is None):
        raise SystemExit("choose exactly one of --subjects or --split-manifest")
    split_assignment_sha256 = None
    if args.split_manifest is not None:
        split_payload = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        selected_subjects = set(int(value) for value in split_payload[args.split])
        split_assignment_sha256 = split_payload.get("assignment_sha256")
    else:
        selected_subjects = set(args.subjects)
    cache_paths = sorted(
        path
        for path in args.cache_root.glob("fastMRI_breast_???_?.cache.h5")
        if int(path.name.split("_")[2]) in selected_subjects
    )
    if not cache_paths:
        raise SystemExit("no evaluation cache files matched")
    cache_metadata = []
    for path in cache_paths:
        with h5py.File(path, "r") as handle:
            cache_metadata.append(
                {
                    "path": path,
                    "subject": int(handle.attrs["subject"]),
                    "segment": int(handle.attrs["segment"]),
                    "slice_indices": [int(value) for value in handle.attrs["slice_indices"]],
                    "shape": tuple(int(value) for value in handle["kspace"].shape),
                }
            )
    shapes = {item["shape"] for item in cache_metadata}
    if len(shapes) != 1:
        raise SystemExit("evaluation cache shapes differ")
    slice_count, coils, total_spokes, readout = next(iter(shapes))
    base_resolution = readout // 2
    slice_positions = (
        list(range(slice_count))
        if args.slice_positions is None
        else list(args.slice_positions)
    )
    if any(value < 0 or value >= slice_count for value in slice_positions):
        raise SystemExit("slice position outside cache")

    full_trajectory = trajectory_to_radians(
        official_trajectory(288, base_resolution), base_resolution, device=device
    )
    full_radius = torch.linalg.vector_norm(full_trajectory, dim=0)
    calibration = full_radius <= args.calibration_fraction * full_radius.max()
    angles = spoke_angles(288)
    map_cache: OrderedDict[tuple[str, int], torch.Tensor] = OrderedDict()

    def load_sample(item: dict, position: int, operator) -> tuple[torch.Tensor, torch.Tensor]:
        with h5py.File(item["path"], "r") as handle:
            cached = np.asarray(handle["kspace"][position], dtype=np.complex64)
        scale = float(np.sqrt(np.mean(np.abs(cached) ** 2)))
        kspace = torch.from_numpy(cached / scale).to(device)[None]
        key = (str(item["path"]), position)
        maps = map_cache.pop(key, None)
        if maps is None:
            flattened = kspace.flatten(start_dim=2)
            maps = estimate_low_frequency_smaps(
                operator,
                flattened[..., calibration],
                full_trajectory[:, calibration],
                calibration_fraction=1.0,
            )
        map_cache[key] = maps
        while len(map_cache) > args.map_cache_size:
            map_cache.popitem(last=False)
        return kspace, maps

    rows = []
    started = time.perf_counter()
    for checkpoint_path in args.checkpoints:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        training = checkpoint["result"]["config"]
        model = SmallUnrolledSSDU(
            base_resolution=training["base_resolution"],
            cascades=training["cascades"],
            regularizer_channels=training["regularizer_channels"],
            regularizer_layers=training["regularizer_layers"],
        ).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        model_label = f"{training['method']}_seed{training['seed']}"
        with torch.no_grad():
            for item in cache_metadata:
                for position in slice_positions:
                    all_kspace, maps = load_sample(item, position, model.operator)
                    physical_slice = item["slice_indices"][position]
                    for frame_size in args.spokes_per_frame:
                        starts = list(range(0, total_spokes, frame_size))
                        if args.frames_per_condition is not None:
                            starts = starts[: args.frames_per_condition]
                        for start in starts:
                            stop = start + frame_size
                            frame_kspace = all_kspace[:, :, start:stop].flatten(start_dim=2)
                            frame_trajectory = trajectory_to_radians(
                                official_trajectory(
                                    frame_size,
                                    base_resolution,
                                    start_spoke=start,
                                ),
                                base_resolution,
                                device=device,
                            )
                            for evaluation_method in args.evaluation_methods:
                                for evaluation_seed in args.evaluation_seeds:
                                    seed = stable_evaluation_seed(
                                        evaluation_seed,
                                        item["subject"],
                                        item["segment"],
                                        physical_slice,
                                        start,
                                    )
                                    split = make_frame_partition(
                                        evaluation_method,
                                        angles,
                                        start,
                                        frame_size,
                                        0.2,
                                        seed,
                                    )
                                    theta = torch.from_numpy(
                                        np.repeat(split.theta, readout)
                                    ).to(device)
                                    loss = torch.from_numpy(
                                        np.repeat(split.loss, readout)
                                    ).to(device)
                                    theta_kspace = frame_kspace[..., theta]
                                    theta_trajectory = frame_trajectory[:, theta]
                                    image = model(
                                        theta_kspace, theta_trajectory, maps
                                    )
                                    loss_prediction = model.predict_kspace(
                                        image, frame_trajectory[:, loss], maps
                                    )
                                    theta_prediction = model.predict_kspace(
                                        image, theta_trajectory, maps
                                    )
                                    rows.append(
                                        {
                                            "model": model_label,
                                            "training_method": training["method"],
                                            "model_seed": training["seed"],
                                            "subject": item["subject"],
                                            "segment": item["segment"],
                                            "slice": physical_slice,
                                            "spokes_per_frame": frame_size,
                                            "start_spoke": start,
                                            "evaluation_method": evaluation_method,
                                            "evaluation_seed": evaluation_seed,
                                            "theta_dc_residual": float(
                                                torch.linalg.vector_norm(
                                                    theta_prediction - theta_kspace
                                                )
                                                / torch.linalg.vector_norm(
                                                    theta_kspace
                                                ).clamp_min(1e-8)
                                            ),
                                            **kspace_metrics(
                                                loss_prediction,
                                                frame_kspace[..., loss],
                                                frame_trajectory[:, loss],
                                                args.calibration_fraction,
                                            ),
                                        }
                                    )

    metrics = (
        "full_normalized_mse",
        "center_excluded_normalized_mse",
        "annulus_mean_normalized_mse",
        "theta_dc_residual",
    )
    per_subject = {}
    for model_label in sorted({row["model"] for row in rows}):
        per_subject[model_label] = {}
        for subject in sorted({row["subject"] for row in rows}):
            selected = [
                row
                for row in rows
                if row["model"] == model_label and row["subject"] == subject
            ]
            if selected:
                per_subject[model_label][str(subject)] = {
                    metric: float(np.mean([row[metric] for row in selected]))
                    for metric in metrics
                }
    summary = {
        model_label: {
            metric: float(
                np.mean(
                    [values[metric] for values in per_subject[model_label].values()]
                )
            )
            for metric in metrics
        }
        for model_label in per_subject
    }
    result = {
        "scope": "common blind measured-kspace evaluation",
        "config": {
            "subjects": sorted(selected_subjects),
            "split_manifest": (
                str(args.split_manifest) if args.split_manifest is not None else None
            ),
            "split": args.split if args.split_manifest is not None else None,
            "split_assignment_sha256": split_assignment_sha256,
            "spokes_per_frame": args.spokes_per_frame,
            "evaluation_methods": args.evaluation_methods,
            "evaluation_seeds": args.evaluation_seeds,
            "slice_positions": slice_positions,
            "frames_per_condition": args.frames_per_condition,
            "calibration_fraction": args.calibration_fraction,
        },
        "summary": summary,
        "per_subject": per_subject,
        "row_count": len(rows),
        "elapsed_seconds": time.perf_counter() - started,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "row_count": len(rows), "elapsed_seconds": result["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
