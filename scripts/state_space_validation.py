"""
scripts/state_space_validation.py
=================================
The confirmatory analysis of docs/state_space_plan_v2.md, exactly as pre-registered.

Reads each dataset's known_start_protocol.json (scripts/known_start_fusion.py) and compares the
revised state-space filter ("kalman") with the current fusion ("fused"):

  primary   dataset-balanced mean improvement in untrimmed same-subject long-segment MAE
            (mean of H and V) over Datasets 1, 3 and 4; two-sided sign-flip permutation test
            (100,000 flips) and a bootstrap 95% CI resampling subjects within datasets
  rule      p < 0.05 and positive; no dataset worse than -0.10 deg on long segments; on every
            dataset, short segments and unseen-subject long segments not worse by > 0.10 deg
  also      per dataset: mean change, its CI, subjects improved, every subject's change,
            trimmed and per-axis results; Dataset 2 the same way, as exploratory

    python scripts/state_space_validation.py

Results: reports/experiments/state_space/validation_v2.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CFG  # noqa: E402

CONFIRMATORY = ("dataset1", "dataset3", "dataset4")
EXPLORATORY = ("dataset2",)
TOLERANCE_DEG = 0.10
N_FLIPS, N_BOOT, SEED = 100_000, 10_000, 0


def per_subject(row: dict, kind: str = "all") -> dict:
    return {s: float(np.mean(v[kind])) for s, v in row["per_subject_deg"].items()}


def improvements(results: dict, length: str = "long", fit: str = "same_subject", kind: str = "all") -> dict:
    """subject -> fused − kalman (positive = the filter is better)."""
    fused = per_subject(results[fit][f"{length}_fused"], kind)
    kalman = per_subject(results[fit][f"{length}_kalman"], kind)
    return {s: fused[s] - kalman[s] for s in sorted(set(fused) & set(kalman))}


def balanced_mean(groups: list) -> float:
    return float(np.mean([np.mean(g) for g in groups]))


def permutation_p(groups: list, rng: np.random.RandomState) -> float:
    """Two-sided sign-flip test on the dataset-balanced mean."""
    observed = abs(balanced_mean(groups))
    flat = np.concatenate(groups)
    bounds = np.cumsum([0] + [len(g) for g in groups])
    signs = rng.choice([-1.0, 1.0], size=(N_FLIPS, len(flat)))
    flipped = signs * flat
    stats = np.mean([flipped[:, bounds[i]:bounds[i + 1]].mean(axis=1) for i in range(len(groups))], axis=0)
    return float((np.sum(np.abs(stats) >= observed - 1e-12) + 1) / (N_FLIPS + 1))


def bootstrap_ci(groups: list, rng: np.random.RandomState) -> list:
    draws = np.empty(N_BOOT)
    for b in range(N_BOOT):
        draws[b] = balanced_mean([g[rng.randint(0, len(g), len(g))] for g in groups])
    return [round(float(v), 4) for v in np.percentile(draws, [2.5, 97.5])]


def dataset_report(results: dict, rng: np.random.RandomState) -> dict:
    long_d = improvements(results)
    values = np.array(list(long_d.values()))
    draws = [values[rng.randint(0, len(values), len(values))].mean() for _ in range(N_BOOT)]
    worse = lambda length, fit: -float(np.mean(list(improvements(results, length, fit).values())))
    rows = {}
    for fit in ("same_subject", "unseen_subject"):
        for length in ("short", "long"):
            for est in ("fused", "kalman"):
                r = results[fit][f"{length}_{est}"]
                rows[f"{fit} {length} {est}"] = {"all_hv": [round(r["mae_h_deg"], 3), round(r["mae_v_deg"], 3)],
                                                 "trimmed_hv": [round(r["excluded_mae_h_deg"], 3),
                                                                round(r["excluded_mae_v_deg"], 3)]}
    return {
        "n_subjects": len(values),
        "long_mean_improvement_deg": round(float(values.mean()), 4),
        "long_improvement_ci95_deg": [round(float(v), 4) for v in np.percentile(draws, [2.5, 97.5])],
        "subjects_improved": int((values > 0).sum()),
        "per_subject_improvement_deg": {s: round(v, 4) for s, v in long_d.items()},
        "short_worsening_deg": round(worse("short", "same_subject"), 4),
        "unseen_long_worsening_deg": round(worse("long", "unseen_subject"), 4),
        "long_trimmed_mean_improvement_deg": round(float(np.mean(list(
            improvements(results, kind="trimmed").values()))), 4),
        "axes": rows,
        "chosen_scales": results.get("state_space_scales"),
    }


def main() -> None:
    root = CFG.paths.project_root
    load = lambda ds: json.load(open(os.path.join(root, "reports", "experiments", "known_start_fusion", ds,
                                                  "known_start_protocol.json"), encoding="utf-8"))
    rng = np.random.RandomState(SEED)
    data = {ds: load(ds) for ds in CONFIRMATORY + EXPLORATORY}
    for ds, r in data.items():
        if r.get("state_space_version") != 2:
            raise SystemExit(f"{ds} was not run with the revised filter (state_space_version 2); "
                             "rerun scripts/known_start_fusion.py")

    groups = [np.array(list(improvements(data[ds]).values())) for ds in CONFIRMATORY]
    delta = balanced_mean(groups)
    p = permutation_p(groups, rng)
    ci = bootstrap_ci(groups, rng)
    reports = {ds: dataset_report(data[ds], rng) for ds in CONFIRMATORY + EXPLORATORY}

    criteria = {
        "positive and permutation p < 0.05": bool(delta > 0 and p < 0.05),
        f"no confirmatory dataset worse than -{TOLERANCE_DEG} deg on long segments":
            all(reports[ds]["long_mean_improvement_deg"] >= -TOLERANCE_DEG for ds in CONFIRMATORY),
        f"short segments not worse by > {TOLERANCE_DEG} deg on any confirmatory dataset":
            all(reports[ds]["short_worsening_deg"] <= TOLERANCE_DEG for ds in CONFIRMATORY),
        f"unseen-subject long segments not worse by > {TOLERANCE_DEG} deg on any confirmatory dataset":
            all(reports[ds]["unseen_long_worsening_deg"] <= TOLERANCE_DEG for ds in CONFIRMATORY),
    }
    out = {
        "plan": "docs/state_space_plan_v2.md",
        "confirmatory": list(CONFIRMATORY), "exploratory": list(EXPLORATORY),
        "primary": {"statistic": "dataset-balanced mean improvement, untrimmed same-subject long-segment MAE "
                                 "(mean of H and V), current fusion minus revised filter",
                    "delta_deg": round(delta, 4), "ci95_deg": ci, "permutation_p": round(p, 5),
                    "n_subjects": int(sum(len(g) for g in groups))},
        "criteria": criteria, "adopt": all(criteria.values()), "datasets": reports,
    }
    out_dir = os.path.join(root, "reports", "experiments", "state_space")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "validation_v2.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"PRIMARY (Datasets 1, 3, 4; {out['primary']['n_subjects']} subjects): "
          f"delta {delta:+.3f} deg, 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}], permutation p {p:.4f}")
    for ds in CONFIRMATORY + EXPLORATORY:
        r = reports[ds]
        tag = "exploratory" if ds in EXPLORATORY else "confirmatory"
        print(f"  {ds} ({tag}): long {r['long_mean_improvement_deg']:+.3f} deg "
              f"[{r['long_improvement_ci95_deg'][0]:+.3f}, {r['long_improvement_ci95_deg'][1]:+.3f}], "
              f"improved {r['subjects_improved']}/{r['n_subjects']} | short worse by {r['short_worsening_deg']:+.3f} "
              f"| unseen long worse by {r['unseen_long_worsening_deg']:+.3f}")
    for name, ok in criteria.items():
        print(f"  [{'x' if ok else ' '}] {name}")
    print(f"  DECISION: {'ADOPT' if out['adopt'] else 'DO NOT ADOPT'}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
