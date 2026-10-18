"""
scripts/known_start_paper_validation.py
=======================================
The decision of docs/known_start_paper_plan.md, exactly as pre-registered, with its Amendment 1.
Reads reports/experiments/known_start_paper/<dataset>/known_start_paper.json for Datasets 1-4.

Two estimators are judged by the same rule, in a fixed order: the candidate (blinks + electrodes +
own-data anchor), then, only if the candidate fails, the within-subject fusion alone ("anchor":
today's detected-saccade estimator + the own-data anchor).

  Tier 1 (decides)  on Datasets 2 and 3, for short and long segments and both axes, the
                    estimator's mean error is below the paper's best published method on that axis,
                    with Tukey's fence and with the paper's excluded share (8 comparisons x 2 rules)
  No harm (decides) on Datasets 1 and 4, the estimator is not worse than ref by more than 0.10 deg on
                    any length and axis (Tukey's fence)
  Reported          Tier 2: saccade windows alone (Tukey's fence per kind) against the paper's
                    combined best; descriptive comparisons with published summary statistics
                    (no inferential test across unmatched published protocols); paired Wilcoxon tests against ref per dataset, length and axis
                    (scripts/subject_statistics.compare), Holm over the 16; every estimator's means

    python scripts/known_start_paper_validation.py

Results: reports/experiments/known_start_paper/validation.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.subject_statistics import compare, holm  # noqa: E402
from src.config import CFG  # noqa: E402

DATASETS = ("dataset1", "dataset2", "dataset3", "dataset4")
PAPER_DATASETS = ("dataset2", "dataset3")
CHECK_DATASETS = ("dataset1", "dataset4")
LENGTHS = ("short", "long")
AXES = ("h", "v")
MARGIN_DEG = 0.10
# Judged in this order (Amendment 1): the second only when the first fails.
JUDGED = ("candidate", "anchor")
# The best published method per row and axis (mean, SD across subjects, method), from Barbara et al.,
# BSPC 86 (2023) and BSPC 90 (2024); the same subjects as the datasets here.
PAPER_BEST = {
    ("dataset2", "short"): {"h": (1.51, 0.55, "signal differencing"), "v": (1.95, 0.29, "signal differencing")},
    ("dataset2", "long"): {"h": (5.23, 2.00, "dual Kalman filter"), "v": (6.59, 3.10, "dual Kalman filter")},
    ("dataset3", "short"): {"h": (1.85, 0.51, "dual Kalman filter + VOR"), "v": (2.19, 0.62, "dual Kalman filter + VOR")},
    ("dataset3", "long"): {"h": (4.64, 1.37, "dual Kalman filter + VOR"), "v": (6.10, 2.58, "dual Kalman filter + VOR")},
}
PAPER_SUBJECTS = {"dataset2": 10, "dataset3": 8}


def load(root: str, dataset: str) -> dict:
    path = os.path.join(root, "reports", "experiments", "known_start_paper", dataset, "known_start_paper.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing {path}; run scripts/known_start_paper.py --dataset {dataset}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def trimmed(summary: dict, name: str) -> dict:
    """subject -> [h, v] trimmed (Tukey) mean error of one estimator."""
    return {s: v["trimmed"] for s, v in summary[name]["per_subject_deg"].items()}


def tier_one(results: dict, name: str) -> dict:
    out = {}
    for dataset in PAPER_DATASETS:
        same = results[dataset]["same_subject"]
        for length in LENGTHS:
            r = same[f"{length}_{name}"]
            for axis in AXES:
                best, _, method = PAPER_BEST[(dataset, length)][axis]
                tukey, share = r[f"excluded_mae_{axis}_deg"], r[f"paper_share_mae_{axis}_deg"]
                out[f"{dataset}/{length}/{axis}"] = {"paper_best": best, "paper_method": method,
                                                     "tukey": tukey, "paper_share": share,
                                                     "met": bool(tukey < best and share < best)}
    return out


def no_harm(results: dict, name: str, datasets=CHECK_DATASETS) -> dict:
    out = {}
    for dataset in datasets:
        same = results[dataset]["same_subject"]
        for length in LENGTHS:
            est, ref = same[f"{length}_{name}"], same[f"{length}_ref"]
            for axis in AXES:
                worse = est[f"excluded_mae_{axis}_deg"] - ref[f"excluded_mae_{axis}_deg"]
                out[f"{dataset}/{length}/{axis}"] = {"worse_by_deg": worse, "met": bool(worse <= MARGIN_DEG)}
    return out


def tier_two(results: dict, name: str) -> dict:
    out = {}
    for dataset in PAPER_DATASETS:
        r = results[dataset]["same_subject"][f"short_{name}"]
        for axis in AXES:
            best = PAPER_BEST[(dataset, "short")][axis][0]
            value = r[f"saccade_windows_trimmed_mae_{axis}_deg"]
            out[f"{dataset}/short/{axis}"] = {"saccade_windows": value, "paper_combined_best": best,
                                              "below": bool(value < best)}
    return out


def descriptive_against_paper(results: dict, name: str) -> dict:
    """Numerical differences only: these are the same subjects, not independent samples.

    Tables 2/3 in the papers contain rounded subject means. However, the papers'
    selected segments, scoring masks, exclusions and (for Dataset 3) calibration
    recordings are not matched here. Keep this a descriptive comparison of
    differently evaluated pipelines, not an inferential claim of method superiority.
    """
    detail = {}
    for dataset in PAPER_DATASETS:
        same = results[dataset]["same_subject"]
        for length in LENGTHS:
            r = same[f"{length}_{name}"]
            n = len(r["per_subject_deg"])
            for axis in AXES:
                best, sd, _ = PAPER_BEST[(dataset, length)][axis]
                key = f"{dataset}/{length}/{axis}"
                ours = r[f"excluded_mae_{axis}_deg"]
                detail[key] = {
                    "ours_mean_deg": ours, "paper_mean_deg": best, "paper_sd_deg": sd,
                    "ours_n_subjects": n, "paper_n_subjects": PAPER_SUBJECTS[dataset],
                    "mean_difference_deg": ours - best,
                    "relative_reduction_percent": 100.0 * (best - ours) / best,
                    "inference_status": "not_computed_protocols_and_exclusion_masks_not_matched",
                    "published_rounded_subject_means_exist": True,
                }
    return detail


def paired_against_ref(results: dict, name: str) -> dict:
    out, raw = {}, {}
    for dataset in DATASETS:
        same = results[dataset]["same_subject"]
        for length in LENGTHS:
            c = compare(trimmed(same, f"{length}_{name}"), trimmed(same, f"{length}_ref"),
                        name, "ref (detected saccades, fair detection)")
            out[f"{dataset}/{length}"] = c
            for axis in AXES:
                raw[f"{dataset}/{length}/{axis}"] = c["wilcoxon_p"][axis]
    adjusted = holm(raw)
    for key, c in out.items():
        c["wilcoxon_p_holm"] = {axis: adjusted[f"{key}/{axis}"] for axis in AXES}
    return out


def estimator_means(results: dict) -> dict:
    return {dataset: {key: {"tukey": [r["excluded_mae_h_deg"], r["excluded_mae_v_deg"]],
                            "paper_share": ([r["paper_share_mae_h_deg"], r["paper_share_mae_v_deg"]]
                                            if "paper_share_mae_h_deg" in r else None),
                            "all": [r["mae_h_deg"], r["mae_v_deg"]]}
                      for key, r in results[dataset]["same_subject"].items()}
            for dataset in DATASETS}


def judge(results: dict, name: str) -> dict:
    tier1, harm = tier_one(results, name), no_harm(results, name)
    return {"tier_one": tier1, "no_harm": harm,
            "passes": bool(all(c["met"] for c in tier1.values()) and all(c["met"] for c in harm.values())),
            "tier_two": tier_two(results, name),
            "descriptive_against_paper": descriptive_against_paper(results, name),
            "paired_against_ref": paired_against_ref(results, name),
            "no_harm_on_paper_datasets": no_harm(results, name, PAPER_DATASETS)}


def validate(results: dict) -> dict:
    decisions = {name: judge(results, name) for name in JUDGED}
    adopted = next((name for name in JUDGED if decisions[name]["passes"]), None)
    return {"plan": "docs/known_start_paper_plan.md (with Amendment 1)", "margin_deg": MARGIN_DEG,
            "statistics_correction": "docs/statistics_correction.md",
            "comparison_scope": "Approximate within-subject replication; lower reported means do not "
                                "establish paired statistical superiority over the papers.",
            "order": list(JUDGED), "adopted": adopted, "adopt": adopted is not None,
            "decisions": decisions, "estimator_means": estimator_means(results),
            "choices": {d: results[d]["choices"] for d in DATASETS},
            "anchor_out_of_part_fixation_mae_deg": {d: results[d]["anchor"]["mean_out_of_part_fixation_mae_deg"]
                                                    for d in DATASETS}}


def archive_invalid_statistics(previous: dict, path: str) -> None:
    """Retain the withdrawn values once, explicitly marked invalid for inference."""
    legacy = {name: decision["welch_against_paper"]
              for name, decision in previous.get("decisions", {}).items()
              if "welch_against_paper" in decision}
    if legacy and not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "status": "withdrawn_invalid_for_inference",
                "reason": "Independent-samples Welch tests were applied to repeated measurements "
                          "of the same subjects. Pairing covariance is unavailable.",
                "correction": "docs/statistics_correction.md",
                "invalid_comparisons": legacy,
            }, f, indent=2, allow_nan=False)


def main() -> None:
    root = CFG.paths.project_root
    results = {d: load(root, d) for d in DATASETS}
    out = validate(results)
    path = os.path.join(root, "reports", "experiments", "known_start_paper", "validation.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            previous = json.load(f)
        archive_invalid_statistics(previous, os.path.join(os.path.dirname(path), "invalid_welch_archive.json"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    for name, decision in out["decisions"].items():
        for part in ("tier_one", "no_harm"):
            for key, c in decision[part].items():
                print(f"{name} {part} {key}: {'met' if c['met'] else 'NOT met'} {c}")
        for key, c in decision["tier_two"].items():
            print(f"{name} tier_two {key}: {c}")
        print(f"{name}: {'passes' if decision['passes'] else 'fails'}")
    print(f"adopted: {out['adopted']}. Saved {path}")


if __name__ == "__main__":
    main()
