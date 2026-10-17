"""
scripts/state_space_decision.py
===============================
Apply the decision rule of docs/state_space_plan.md to a known-start fusion run.

Reads reports/experiments/known_start_fusion/<dataset>/known_start_protocol.json (written by
scripts/known_start_fusion.py) and compares a candidate estimator with the current fusion:

  primary    untrimmed same-subject long-segment fixation MAE, mean of H and V, paired per
             subject: subjects improved, mean change, two-sided Wilcoxon signed-rank p
  guards     short-segment MAE and unseen-subject long-segment MAE must not get worse by more
             than 0.10 deg (untrimmed, mean of H and V)
  context    the full ladder (XGBoost alone, fusion, state-space) untrimmed and trimmed

    python scripts/state_space_decision.py --dataset dataset2
    python scripts/state_space_decision.py --dataset dataset2 --candidate kalman_adaptive

Results: reports/experiments/state_space/<dataset>/decision.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CFG  # noqa: E402

MIN_IMPROVED = 7          # of 10 subjects (Dataset 2); scaled to other cohort sizes as 70%
MAX_P = 0.05
MAX_WORSENING_DEG = 0.10
LADDER = ("absolute", "fused", "kalman", "kalman_adaptive")


def mean_hv(row: dict, kind: str = "all") -> dict:
    """Per-subject mean of the H and V error for one estimator row."""
    return {s: float(np.mean(v[kind])) for s, v in row["per_subject_deg"].items()}


def paired(candidate: dict, reference: dict) -> dict:
    subjects = sorted(set(candidate) & set(reference))
    c = np.array([candidate[s] for s in subjects])
    r = np.array([reference[s] for s in subjects])
    diff = r - c  # positive = candidate better
    p = float(wilcoxon(c, r, alternative="two-sided").pvalue) if np.any(diff != 0) else 1.0
    return {"n_subjects": len(subjects), "subjects_improved": int((diff > 0).sum()),
            "mean_improvement_deg": round(float(diff.mean()), 4), "wilcoxon_p": round(p, 5),
            "candidate_mean_deg": round(float(c.mean()), 4), "reference_mean_deg": round(float(r.mean()), 4)}


def overall(row: dict, kind: str) -> float:
    return float(np.mean(list(mean_hv(row, kind).values())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--candidate", default="kalman", choices=["kalman", "kalman_adaptive"])
    args = parser.parse_args()

    root = CFG.paths.project_root
    path = os.path.join(root, "reports", "experiments", "known_start_fusion", args.dataset,
                        "known_start_protocol.json")
    results = json.load(open(path, encoding="utf-8"))
    same, unseen = results["same_subject"], results["unseen_subject"]
    cand = args.candidate
    if f"long_{cand}" not in same:
        raise SystemExit(f"{path} has no {cand} rows; rerun scripts/known_start_fusion.py")

    primary = paired(mean_hv(same[f"long_{cand}"]), mean_hv(same["long_fused"]))
    needed = int(np.ceil(MIN_IMPROVED / 10 * primary["n_subjects"]))
    guards = {}
    for name, block, key in (("short, same subject", same, "short"), ("long, unseen subject", unseen, "long")):
        worse = overall(block[f"{key}_{cand}"], "all") - overall(block[f"{key}_fused"], "all")
        guards[name] = {"worsening_deg": round(worse, 4), "ok": bool(worse <= MAX_WORSENING_DEG)}
    criteria = {
        f"improves for at least {needed} of {primary['n_subjects']} subjects": primary["subjects_improved"] >= needed,
        f"Wilcoxon p < {MAX_P}": primary["wilcoxon_p"] < MAX_P,
        f"no guard metric worse by more than {MAX_WORSENING_DEG} deg": all(g["ok"] for g in guards.values()),
    }
    ladder = {}
    for est in LADDER:
        for length in ("short", "long"):
            row = same.get(f"{length}_{est}")
            if row:
                ladder[f"{length}_{est}"] = {
                    "all_hv": [round(row["mae_h_deg"], 3), round(row["mae_v_deg"], 3)],
                    "trimmed_hv": [round(row["excluded_mae_h_deg"], 3), round(row["excluded_mae_v_deg"], 3)]}
    decision = {
        "plan": "docs/state_space_plan.md", "dataset": args.dataset, "candidate": cand, "reference": "fused",
        "primary": {"metric": "untrimmed same-subject long-segment fixation MAE, mean of H and V", **primary},
        "guards": guards, "criteria": criteria, "adopt": all(criteria.values()), "ladder_same_subject": ladder,
    }
    out_dir = os.path.join(root, "reports", "experiments", "state_space", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"decision_{cand}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2)

    print(f"{args.dataset}: {cand} vs current fusion, untrimmed long segments (mean H/V):")
    print(f"  {primary['candidate_mean_deg']:.3f} vs {primary['reference_mean_deg']:.3f} deg, "
          f"improved {primary['subjects_improved']}/{primary['n_subjects']}, "
          f"mean change {primary['mean_improvement_deg']:+.3f} deg, Wilcoxon p {primary['wilcoxon_p']:.4f}")
    for name, g in guards.items():
        print(f"  guard {name}: {g['worsening_deg']:+.3f} deg ({'ok' if g['ok'] else 'FAILS'})")
    for name, ok in criteria.items():
        print(f"  [{'x' if ok else ' '}] {name}")
    print(f"  DECISION: {'ADOPT' if decision['adopt'] else 'DO NOT ADOPT'}")
    print("  ladder (same subject, untrimmed H/V | trimmed H/V):")
    for key, v in ladder.items():
        print(f"    {key:22s} {v['all_hv'][0]:.2f} / {v['all_hv'][1]:.2f} | {v['trimmed_hv'][0]:.2f} / {v['trimmed_hv'][1]:.2f}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
