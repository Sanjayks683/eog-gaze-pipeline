"""
scripts/known_start_paper.py
============================
The closer, approximate within-subject known-start comparison with Barbara et al.
(docs/known_start_paper_plan.md; src/evaluation/known_start_paper.py).

The anchor: for each subject and each of the three protocol parts, XGBoost trained on the windows
lying wholly inside that part, with the features and training settings of
scripts/known_start_fusion.py (60 s past-only robust line, context + range features, weighted
training), predicting every window of the recording; per sample, the latest prediction whose
window has ended. Only the test subject's own data is used, as in the paper.

    python scripts/known_start_paper.py --dataset dataset2

Results: reports/experiments/known_start_paper/<dataset>/known_start_paper.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.known_start_fusion import feature_matrix  # noqa: E402
from scripts.nested_cv import evaluate  # noqa: E402
from src.config import CFG, load_config_from_yaml, window_samples  # noqa: E402
from src.evaluation.known_start import PAPER_KNOWN_START  # noqa: E402
from src.evaluation.known_start_paper import run_paper_protocol  # noqa: E402
from src.features.regression_matrix import load_unified_trials, stack_features  # noqa: E402
from src.models.classical_ml import fit_predict_regression_fold  # noqa: E402

FEATURE_BLOCKS = ["engineered", "context", "range"]


def causal_series(starts: np.ndarray, win: int, pred: np.ndarray, n: int) -> np.ndarray:
    """(n, 2): at each sample, the latest window prediction whose window has ended (NaN before the first)."""
    ends = starts + win
    order = np.argsort(ends, kind="stable")
    j = np.searchsorted(ends[order], np.arange(n), side="right") - 1
    series = np.full((n, 2), np.nan)
    series[j >= 0] = pred[order][j[j >= 0]]
    return series


def make_anchor_fn(matrix: dict, X: np.ndarray, y: np.ndarray, fixation: np.ndarray, log: list):
    """anchor_fn(trial, d) for run_paper_protocol: one model per part, trained on that part only."""
    def anchor_fn(trial, d):
        rows = np.flatnonzero(matrix["subject"] == trial.subject_id)
        starts, win, n = matrix["window_start"][rows], window_samples(trial.fs), len(d["target"])
        out = np.full((len(d["ranges"]), n, 2), np.nan)
        for k, (lo, hi) in enumerate(d["ranges"]):
            inside = (starts >= lo) & (starts + win <= hi)
            pred = np.full_like(y, np.nan)
            p, _, kept = fit_predict_regression_fold(X, y, rows[inside], rows, "xgb", False, fixation,
                                                     CFG.cv.regression_train_windows)
            pred[kept] = p
            out[k] = causal_series(starts, win, pred[rows], n)
            # How good the anchor is where it is used: windows wholly outside its training part.
            other = rows[(starts + win <= lo) | (starts >= hi)]
            scored = evaluate(y[other], pred[other], matrix["subject"][other], fixation[other])
            log.append({"subject": str(trial.subject_id), "part": k, "train_windows": int(inside.sum()),
                        "out_of_part_fixation_mae_deg": [round(scored["fixation_mae_h_deg"], 4),
                                                         round(scored["fixation_mae_v_deg"], 4)]})
        return out
    return anchor_fn


def print_table(results: dict, dataset: str) -> None:
    same = results["same_subject"]
    print(f"\n{'estimator':<22} {'Tukey fence H / V':>18} {'paper share H / V':>18} {'saccade windows H / V':>22}")
    for key, r in same.items():
        paper = (f"{r['paper_share_mae_h_deg']:5.2f} / {r['paper_share_mae_v_deg']:5.2f}"
                 if "paper_share_mae_h_deg" in r else "       -       ")
        sacc = (f"{r['saccade_windows_trimmed_mae_h_deg']:5.2f} / {r['saccade_windows_trimmed_mae_v_deg']:5.2f}"
                if "saccade_windows_trimmed_mae_h_deg" in r else "       -       ")
        print(f"{key:<22} {r['excluded_mae_h_deg']:7.2f} / {r['excluded_mae_v_deg']:5.2f}    {paper:>18} {sacc:>22}")
    for method, segments, h, v, share in PAPER_KNOWN_START.get(dataset, []):
        print(f"{method} ({segments}): {h:.2f} / {v:.2f}, {share:.1%} excluded")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=["dataset1", "dataset2", "dataset3", "dataset4"])
    parser.add_argument("--xgb-device", default="cuda")
    parser.add_argument("--white-noise-absolute", action="store_true", help="exploratory ablation (docs/white_noise_ablation.md): treat the absolute estimate's error as white noise only; results go to reports/experiments/state_space/white_noise/")
    args = parser.parse_args()
    if args.white_noise_absolute:
        import src.evaluation.state_space as state_space
        state_space.WHITE_FRACTION = 1.0

    root = CFG.paths.project_root
    config = f"configs/{args.dataset}_range_causal_weighted.yaml"
    load_config_from_yaml(os.path.join(root, config))
    CFG.cv.xgb_device = args.xgb_device
    trials = load_unified_trials()
    matrix = feature_matrix(args.dataset, trials)
    X = stack_features(matrix, FEATURE_BLOCKS)
    y, fixation = matrix["y"].astype(np.float64), matrix["fixation"]

    t0, log = time.time(), []
    results = run_paper_protocol(trials, anchor_fn=make_anchor_fn(matrix, X, y, fixation, log))
    anchor_mae = np.array([entry["out_of_part_fixation_mae_deg"] for entry in log])
    results["anchor"] = {
        "description": "per subject and part, XGBoost trained on that part's windows only, predicting the rest",
        "config": config, "feature_blocks": FEATURE_BLOCKS, "train_windows": CFG.cv.regression_train_windows,
        "xgb_device": CFG.cv.xgb_device, "per_part": log,
        "mean_out_of_part_fixation_mae_deg": anchor_mae.mean(axis=0).round(4).tolist(),
    }
    results["runtime_sec"] = round(time.time() - t0)

    out_dir = (os.path.join(root, "reports", "experiments", "state_space", "white_noise", "within_subject", args.dataset)
               if args.white_noise_absolute else
               os.path.join(root, "reports", "experiments", "known_start_paper", args.dataset))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "known_start_paper.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print_table(results, args.dataset)
    print(f"anchor out of part: {results['anchor']['mean_out_of_part_fixation_mae_deg']}; choices: {results['choices']}")
    print(f"Saved {path} ({results['runtime_sec']}s)")


if __name__ == "__main__":
    main()
