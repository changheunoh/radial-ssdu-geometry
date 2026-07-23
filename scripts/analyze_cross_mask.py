"""Analyze whether blind-mask geometry changes 72-spoke method rankings."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from trajectory_ssdu.statistics import bootstrap_mean_ci, holm_adjust


METHODS = (
    "random",
    "angular_stratified",
    "golden_interleaved",
    "temporal_angular_balanced",
)
MASKS = METHODS
MODEL_SEEDS = (0, 1, 2)
PRIMARY_METRICS = (
    "center_excluded_normalized_mse",
    "annulus_mean_normalized_mse",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        type=Path,
        nargs="+",
        required=True,
        help="Directories containing complementary 72-spoke evaluation JSON files.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument(
        "--split", choices=["train", "validation", "test"], default="test"
    )
    parser.add_argument("--exclude-subjects", type=int, nargs="*", default=[])
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260722)
    return parser.parse_args()


def load_values(
    roots: list[Path],
    excluded_subjects: set[int],
    included_subjects: set[int] | None,
) -> tuple[dict[tuple, float], list[int], set[str], int]:
    sums: dict[tuple, float] = defaultdict(float)
    counts: dict[tuple, int] = defaultdict(int)
    subjects = set()
    split_hashes = set()
    rows_used = 0
    paths = sorted({path for root in roots for path in root.glob("*.json")})
    if not paths:
        raise SystemExit("no evaluation JSON files found")
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "rows" not in payload or "config" not in payload:
            continue
        split_hash = payload["config"].get("split_assignment_sha256")
        if split_hash:
            split_hashes.add(split_hash)
        for row in payload["rows"]:
            if int(row["spokes_per_frame"]) != 72:
                continue
            method = row["training_method"]
            mask = row["evaluation_method"]
            seed = int(row["model_seed"])
            subject = int(row["subject"])
            if (
                method not in METHODS
                or mask not in MASKS
                or seed not in MODEL_SEEDS
                or subject in excluded_subjects
                or (
                    included_subjects is not None
                    and subject not in included_subjects
                )
            ):
                continue
            subjects.add(subject)
            rows_used += 1
            for metric in PRIMARY_METRICS:
                key = (method, seed, subject, mask, metric)
                sums[key] += float(row[metric])
                counts[key] += 1
    values = {key: sums[key] / counts[key] for key in sums}
    subject_list = sorted(subjects)
    missing = [
        (method, seed, subject, mask, metric)
        for method in METHODS
        for seed in MODEL_SEEDS
        for subject in subject_list
        for mask in MASKS
        for metric in PRIMARY_METRICS
        if (method, seed, subject, mask, metric) not in values
    ]
    if missing:
        raise SystemExit(
            f"incomplete 4x4 cross-mask matrix: {len(missing)} aggregates missing; "
            f"first={missing[0]}"
        )
    if len(split_hashes) > 1:
        raise SystemExit(f"evaluation files use different subject splits: {split_hashes}")
    return values, subject_list, split_hashes, rows_used


def subject_array(
    values: dict[tuple, float],
    subjects: list[int],
    method: str,
    mask: str,
    metric: str,
) -> np.ndarray:
    return np.asarray(
        [
            np.mean(
                [
                    values[(method, seed, subject, mask, metric)]
                    for seed in MODEL_SEEDS
                ]
            )
            for subject in subjects
        ],
        dtype=np.float64,
    )


def paired_summary(
    differences: np.ndarray,
    bootstrap_samples: int,
    rng: np.random.Generator,
) -> dict:
    test = wilcoxon(differences, alternative="two-sided", method="auto")
    return {
        "paired_mean_difference": float(np.mean(differences)),
        "paired_median_difference": float(np.median(differences)),
        "bootstrap_95_ci_of_mean": bootstrap_mean_ci(
            differences, bootstrap_samples, rng
        ),
        "wilcoxon_p_uncorrected": float(test.pvalue),
        "subjects_better": int(np.sum(differences < 0)),
        "subjects_worse": int(np.sum(differences > 0)),
        "subjects_equal": int(np.sum(differences == 0)),
    }


def main() -> None:
    args = parse_args()
    included_subjects = None
    if args.split_manifest is not None:
        split_payload = json.loads(
            args.split_manifest.read_text(encoding="utf-8")
        )
        included_subjects = set(int(value) for value in split_payload[args.split])
    values, subjects, split_hashes, row_count = load_values(
        args.input_root, set(args.exclude_subjects), included_subjects
    )
    rng = np.random.default_rng(args.seed)
    matrix = []
    rankings = []
    method_contrasts = []
    matched_mask_interactions = []
    for metric in PRIMARY_METRICS:
        arrays = {
            (method, mask): subject_array(values, subjects, method, mask, metric)
            for method in METHODS
            for mask in MASKS
        }
        for mask in MASKS:
            means = {
                method: float(np.mean(arrays[(method, mask)])) for method in METHODS
            }
            matrix.extend(
                {
                    "metric": metric,
                    "training_method": method,
                    "evaluation_mask": mask,
                    "subject_mean": means[method],
                    "subject_median": float(np.median(arrays[(method, mask)])),
                }
                for method in METHODS
            )
            family = []
            baseline = arrays[("random", mask)]
            for method in METHODS[1:]:
                differences = arrays[(method, mask)] - baseline
                family.append(
                    {
                        "metric": metric,
                        "evaluation_mask": mask,
                        "method": method,
                        "baseline": "random",
                        **paired_summary(
                            differences, args.bootstrap_samples, rng
                        ),
                    }
                )
            for row, adjusted in zip(
                family,
                holm_adjust([row["wilcoxon_p_uncorrected"] for row in family]),
            ):
                row["wilcoxon_p_holm_within_mask_metric"] = adjusted
            method_contrasts.extend(family)
            rankings.append(
                {
                    "metric": metric,
                    "evaluation_mask": mask,
                    "ranking_lower_is_better": sorted(METHODS, key=means.get),
                }
            )

        family = []
        for method in METHODS[1:]:
            contrast_matched = (
                arrays[(method, method)] - arrays[("random", method)]
            )
            contrast_random = (
                arrays[(method, "random")] - arrays[("random", "random")]
            )
            family.append(
                {
                    "metric": metric,
                    "method": method,
                    "definition": (
                        "(method-random) under matched mask minus "
                        "(method-random) under random mask"
                    ),
                    **paired_summary(
                        contrast_matched - contrast_random,
                        args.bootstrap_samples,
                        rng,
                    ),
                }
            )
        for row, adjusted in zip(
            family,
            holm_adjust([row["wilcoxon_p_uncorrected"] for row in family]),
        ):
            row["wilcoxon_p_holm_within_metric"] = adjusted
        matched_mask_interactions.extend(family)

    result = {
        "scope": "post-hoc 72-spoke 4x4 training-partition/evaluation-mask analysis",
        "split_assignment_sha256": next(iter(split_hashes), None),
        "subjects": len(subjects),
        "split": args.split if args.split_manifest is not None else None,
        "excluded_subjects": sorted(set(args.exclude_subjects)),
        "raw_rows_used": row_count,
        "aggregation": (
            "mean frames, slices, and segments within subject/model seed; "
            "then mean over three model seeds"
        ),
        "metric_matrix": matrix,
        "rankings": rankings,
        "method_vs_random_by_evaluation_mask": method_contrasts,
        "matched_mask_interactions": matched_mask_interactions,
        "interpretation": (
            "A negative matched-mask interaction means that a training method "
            "appears more favorable under its own evaluation geometry."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "subjects": len(subjects),
                "matched_mask_interactions": len(matched_mask_interactions),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
