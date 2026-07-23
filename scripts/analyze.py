"""Subject-level statistical analysis for the formal SSDU experiment."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from trajectory_ssdu.statistics import (
    acceleration_interaction,
    bootstrap_mean_ci,
    holm_adjust,
)


METHODS = (
    "random",
    "angular_stratified",
    "golden_interleaved",
    "temporal_angular_balanced",
)
METRICS = (
    "center_excluded_normalized_mse",
    "annulus_mean_normalized_mse",
    "full_normalized_mse",
    "theta_dc_residual",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument(
        "--include-subjects",
        type=int,
        nargs="*",
        help="Optional frozen sensitivity subset; all subjects are used by default.",
    )
    parser.add_argument(
        "--subject-protocol",
        type=Path,
        help=(
            "Read repeat_examination_sensitivity.included_test_subjects "
            "from a protocol JSON."
        ),
    )
    parser.add_argument(
        "--exclude-acquisition-groups",
        nargs="*",
        default=[],
        metavar="SUBJECT:SEGMENT",
        help="Post-hoc sensitivity exclusions applied before subject aggregation.",
    )
    parser.add_argument(
        "--interaction-role",
        choices=["exploratory", "confirmatory"],
        default="exploratory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.include_subjects is not None and args.subject_protocol is not None:
        raise SystemExit("choose either --include-subjects or --subject-protocol")
    if args.subject_protocol is not None:
        protocol = json.loads(args.subject_protocol.read_text(encoding="utf-8"))
        included_subjects = set(
            protocol["repeat_examination_sensitivity"]["included_test_subjects"]
        )
    else:
        included_subjects = (
            None if args.include_subjects is None else set(args.include_subjects)
        )
    excluded_groups = set()
    for value in args.exclude_acquisition_groups:
        try:
            subject, segment = (int(part) for part in value.split(":", 1))
        except ValueError as error:
            raise SystemExit(
                f"invalid acquisition group {value!r}; expected SUBJECT:SEGMENT"
            ) from error
        excluded_groups.add((subject, segment))
    paths = sorted(args.input_root.glob("eval_*_seed?.json"))
    if len(paths) != 12:
        raise SystemExit(f"expected 12 evaluation results, found {len(paths)}")

    accumulators: dict[tuple, list[float]] = defaultdict(list)
    split_hashes = set()
    row_count = 0
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        split_hashes.add(payload["config"]["split_assignment_sha256"])
        for row in payload["rows"]:
            if included_subjects is not None and int(row["subject"]) not in included_subjects:
                continue
            if (int(row["subject"]), int(row["segment"])) in excluded_groups:
                continue
            row_count += 1
            for metric in METRICS:
                key = (
                    row["training_method"],
                    int(row["model_seed"]),
                    int(row["subject"]),
                    int(row["spokes_per_frame"]),
                    metric,
                )
                accumulators[key].append(float(row[metric]))
    if len(split_hashes) != 1:
        raise SystemExit(f"evaluation results use different split manifests: {split_hashes}")

    per_seed_subject = {
        key: float(np.mean(values)) for key, values in accumulators.items()
    }
    subject_means: dict[tuple, float] = {}
    for method in METHODS:
        for spokes in (24, 36, 72):
            for metric in METRICS:
                subjects = sorted(
                    {
                        key[2]
                        for key in per_seed_subject
                        if key[0] == method and key[3] == spokes and key[4] == metric
                    }
                )
                for subject in subjects:
                    values = [
                        per_seed_subject[(method, seed, subject, spokes, metric)]
                        for seed in (0, 1, 2)
                    ]
                    subject_means[(method, subject, spokes, metric)] = float(np.mean(values))

    rng = np.random.default_rng(args.seed)
    comparisons = []
    seed_stability = []
    for spokes in (24, 36, 72):
        for metric in METRICS:
            for method in METHODS:
                seed_means = []
                for seed in (0, 1, 2):
                    values = [
                        value
                        for (candidate, candidate_seed, _, candidate_spokes, candidate_metric), value
                        in per_seed_subject.items()
                        if candidate == method
                        and candidate_seed == seed
                        and candidate_spokes == spokes
                        and candidate_metric == metric
                    ]
                    seed_means.append(float(np.mean(values)))
                seed_stability.append(
                    {
                        "method": method,
                        "spokes_per_frame": spokes,
                        "metric": metric,
                        "seed_means": seed_means,
                        "seed_mean": float(np.mean(seed_means)),
                        "between_seed_sd": float(np.std(seed_means, ddof=1)),
                    }
                )

            family = []
            for method in METHODS[1:]:
                subjects = sorted(
                    subject
                    for candidate, subject, candidate_spokes, candidate_metric in subject_means
                    if candidate == method
                    and candidate_spokes == spokes
                    and candidate_metric == metric
                )
                method_values = np.asarray(
                    [subject_means[(method, subject, spokes, metric)] for subject in subjects]
                )
                random_values = np.asarray(
                    [subject_means[("random", subject, spokes, metric)] for subject in subjects]
                )
                differences = method_values - random_values
                test = wilcoxon(
                    differences, alternative="two-sided", method="auto"
                )
                family.append(
                    {
                        "method": method,
                        "baseline": "random",
                        "spokes_per_frame": spokes,
                        "metric": metric,
                        "subjects": len(subjects),
                        "mean_method": float(np.mean(method_values)),
                        "mean_random": float(np.mean(random_values)),
                        "paired_mean_difference": float(np.mean(differences)),
                        "paired_median_difference": float(np.median(differences)),
                        "paired_mean_difference_bootstrap_95_ci": bootstrap_mean_ci(
                            differences, args.bootstrap_samples, rng
                        ),
                        "wilcoxon_statistic": float(test.statistic),
                        "wilcoxon_p_uncorrected": float(test.pvalue),
                    }
                )
            adjusted = holm_adjust([row["wilcoxon_p_uncorrected"] for row in family])
            for row, p_value in zip(family, adjusted):
                row["wilcoxon_p_holm"] = p_value
            comparisons.extend(family)

    primary_metrics = (
        "center_excluded_normalized_mse",
        "annulus_mean_normalized_mse",
    )
    interactions = []
    for metric in primary_metrics:
        subjects = sorted(
            subject
            for candidate, subject, spokes, candidate_metric in subject_means
            if candidate == "temporal_angular_balanced"
            and spokes == 72
            and candidate_metric == metric
        )
        method_differences = {}
        for spokes in (24, 36, 72):
            method_differences[spokes] = np.asarray(
                [
                    subject_means[
                        ("temporal_angular_balanced", subject, spokes, metric)
                    ]
                    - subject_means[("random", subject, spokes, metric)]
                    for subject in subjects
                ]
            )
        values = acceleration_interaction(
            method_differences[24],
            method_differences[36],
            method_differences[72],
        )
        test = wilcoxon(values, alternative="less", method="auto")
        interactions.append(
            {
                "method": "temporal_angular_balanced",
                "metric": metric,
                "subjects": len(subjects),
                "definition": "d72 - 0.5 * (d24 + d36), where d=method-random",
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "bootstrap_95_ci_of_mean": bootstrap_mean_ci(
                    values, args.bootstrap_samples, rng
                ),
                "wilcoxon_alternative": "less",
                "wilcoxon_p_uncorrected": float(test.pvalue),
            }
        )
    for row, p_value in zip(
        interactions,
        holm_adjust([row["wilcoxon_p_uncorrected"] for row in interactions]),
    ):
        row["wilcoxon_p_holm_across_two_primary_metrics"] = p_value

    result = {
        "scope": "formal subject-level paired SSDU analysis",
        "split_assignment_sha256": split_hashes.pop(),
        "input_files": [str(path) for path in paths],
        "raw_evaluation_rows": row_count,
        "aggregation": (
            "mean over evaluation masks, frames, slices, and segments within each "
            "subject/model seed; then mean over three model seeds per subject"
        ),
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.seed,
        "included_subjects": (
            None if included_subjects is None else sorted(included_subjects)
        ),
        "excluded_acquisition_groups": [
            {"subject": subject, "segment": segment}
            for subject, segment in sorted(excluded_groups)
        ],
        "comparisons": comparisons,
        "seed_stability": seed_stability,
        "acceleration_interaction_role": args.interaction_role,
        "acceleration_interactions": interactions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"comparisons": len(comparisons), "rows": row_count}, indent=2))


if __name__ == "__main__":
    main()
