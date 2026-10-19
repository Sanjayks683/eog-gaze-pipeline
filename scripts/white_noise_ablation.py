"""
scripts/white_noise_ablation.py
===============================
Analysis of the exploratory ablation planned in docs/white_noise_ablation.md: the adopted
state-space fusion (absolute error = persistent AR(1) bias + small white part) against the same
filter with the absolute error treated as white noise only (--white-noise-absolute runs).

First a sanity check: every estimator that does not use the filter must reproduce the adopted runs
exactly, or the comparison is invalid. Then, per subject, the white-noise filter's MAE minus the
adopted filter's (mean of H and V; positive = the persistent bias helps):

  fusion          cross-subject fusion (scripts/known_start_fusion.py), untrimmed same-subject long
                  segments; dataset-balanced mean over Datasets 1, 3, 4 with the sign-flip test and
                  subject bootstrap of scripts/state_space_validation.py; Dataset 2 separately
  within subject  the paper's estimator (scripts/known_start_paper.py candidate, and the anchor
                  alone), long and short segments, every dataset

    python scripts/white_noise_ablation.py

Results: reports/experiments/state_space/white_noise/ablation.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.state_space_validation import (CONFIRMATORY, SEED, balanced_mean, bootstrap_ci,  # noqa: E402
                                            permutation_p)
from src.config import CFG  # noqa: E402

DATASETS = ("dataset1", "dataset2", "dataset3", "dataset4")
FILTERED_FUSION = ("short_kalman", "long_kalman")
FILTERED_WITHIN = ("short_anchor", "short_candidate", "long_anchor", "long_candidate")


def load(*parts) -> dict:
    with open(os.path.join(CFG.paths.project_root, "reports", "experiments", *parts), encoding="utf-8") as f:
        return json.load(f)


def per_subject(row: dict, kind: str = "all") -> dict:
    return {s: float(np.mean(v[kind])) for s, v in row["per_subject_deg"].items()}


def sanity(adopted: dict, white: dict, filtered: tuple, label: str) -> None:
    """Every estimator outside `filtered` must be identical in both runs."""
    for key, row in adopted["same_subject"].items():
        if key in filtered:
            continue
        a, b = row["per_subject_deg"], white["same_subject"][key]["per_subject_deg"]
        for s in a:
            if not np.allclose(a[s]["all"], b[s]["all"], atol=1e-9, rtol=0):
                raise SystemExit(f"sanity check failed: {label} {key} {s} {a[s]['all']} != {b[s]['all']}")


def difference(adopted: dict, white: dict, key: str, kind: str = "all") -> dict:
    """subject -> white-noise MAE minus adopted MAE (mean of H and V)."""
    a, w = per_subject(adopted["same_subject"][key], kind), per_subject(white["same_subject"][key], kind)
    return {s: w[s] - a[s] for s in sorted(a)}


def summary(diff: dict, rng: np.random.RandomState) -> dict:
    v = np.array(list(diff.values()))
    draws = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(10_000)]
    return {"n_subjects": len(v), "mean_deg": round(float(v.mean()), 4),
            "ci95_deg": [round(float(x), 4) for x in np.percentile(draws, [2.5, 97.5])],
            "subjects_better_with_bias": int((v > 0).sum()), "subjects_worse": int((v < 0).sum()),
            "per_subject_deg": {s: round(x, 4) for s, x in diff.items()}}


def axes(adopted: dict, white: dict, key: str) -> dict:
    a, w = adopted["same_subject"][key], white["same_subject"][key]
    return {"adopted_all_hv": [round(a["mae_h_deg"], 3), round(a["mae_v_deg"], 3)],
            "white_all_hv": [round(w["mae_h_deg"], 3), round(w["mae_v_deg"], 3)]}


def main() -> None:
    rng = np.random.RandomState(SEED)
    out = {"plan": "docs/white_noise_ablation.md", "exploratory": True,
           "difference": "white-noise filter MAE minus adopted filter MAE, mean of H and V; positive = the "
                         "persistent bias helps", "fusion": {}, "within_subject": {}}

    fusion = {d: (load("known_start_fusion", d, "known_start_protocol.json"),
                  load("state_space", "white_noise", "fusion", d, "known_start_protocol.json")) for d in DATASETS}
    within = {d: (load("known_start_paper", d, "known_start_paper.json"),
                  load("state_space", "white_noise", "within_subject", d, "known_start_paper.json")) for d in DATASETS}
    for d in DATASETS:
        sanity(*fusion[d], FILTERED_FUSION, f"fusion {d}")
        sanity(*within[d], FILTERED_WITHIN, f"within {d}")
    out["sanity_check"] = "passed: every estimator that does not use the filter is identical in both runs"
    print(out["sanity_check"])

    groups = [np.array(list(difference(*fusion[d], "long_kalman").values())) for d in CONFIRMATORY]
    out["fusion"]["primary"] = {
        "statistic": "dataset-balanced mean over Datasets 1, 3, 4, untrimmed same-subject long segments",
        "delta_deg": round(balanced_mean(groups), 4), "ci95_deg": bootstrap_ci(groups, rng),
        "permutation_p": round(permutation_p(groups, rng), 5), "n_subjects": int(sum(len(g) for g in groups))}
    for d in DATASETS:
        out["fusion"][d] = {
            "long": summary(difference(*fusion[d], "long_kalman"), rng),
            "long_trimmed": summary(difference(*fusion[d], "long_kalman", "trimmed"), rng),
            "short": summary(difference(*fusion[d], "short_kalman"), rng),
            "axes_long": axes(*fusion[d], "long_kalman"), "axes_short": axes(*fusion[d], "short_kalman"),
            "white_scales": fusion[d][1].get("state_space_scales")}
    for d in DATASETS:
        out["within_subject"][d] = {f"{length}_{est}": summary(difference(*within[d], f"{length}_{est}"), rng)
                                    for length in ("long", "short") for est in ("candidate", "anchor")}
        out["within_subject"][d]["axes"] = {f"{length}_{est}": axes(*within[d], f"{length}_{est}")
                                            for length in ("long", "short") for est in ("candidate", "anchor")}

    p = out["fusion"]["primary"]
    print(f"fusion, primary (D1, D3, D4): white minus adopted {p['delta_deg']:+.3f} deg, 95% CI {p['ci95_deg']}, "
          f"p = {p['permutation_p']}")
    for d in DATASETS:
        f = out["fusion"][d]
        print(f"  {d} fusion: long {f['long']['mean_deg']:+.3f} {f['long']['ci95_deg']} "
              f"({f['long']['subjects_better_with_bias']}/{f['long']['n_subjects']} better with bias), "
              f"short {f['short']['mean_deg']:+.3f}; long H/V adopted {f['axes_long']['adopted_all_hv']} "
              f"white {f['axes_long']['white_all_hv']}")
    for d in DATASETS:
        w = out["within_subject"][d]
        print(f"  {d} within: long candidate {w['long_candidate']['mean_deg']:+.3f} {w['long_candidate']['ci95_deg']} "
              f"({w['long_candidate']['subjects_better_with_bias']}/{w['long_candidate']['n_subjects']}), "
              f"short candidate {w['short_candidate']['mean_deg']:+.3f}; long H/V adopted "
              f"{w['axes']['long_candidate']['adopted_all_hv']} white {w['axes']['long_candidate']['white_all_hv']}")

    path = os.path.join(CFG.paths.project_root, "reports", "experiments", "state_space", "white_noise", "ablation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
