"""
scripts/balanced_training.py
============================
Does weighting rare target positions fix the centre-vs-periphery gap?

scripts/peripheral_error.py shows that on Datasets 1 and 4 most fixation windows sit near
the centre (66% and 58%), because their second cue returns there, and that error at other
target positions is two to three times higher. A mean over such windows is dominated by the
easy ones, and a model fitted on them has every reason to stay central.

This runs the dataset's selected real-time setting twice under the same 5-fold cross-subject
split: once as it is, once with each training window weighted by the inverse density of its
target position (a 2-D histogram over the screen, weights normalised to mean 1 and clipped).
Both are scored overall and per eccentricity band, so a gain at the periphery that costs the
centre is visible rather than hidden in the mean.

    python scripts/balanced_training.py --dataset dataset4
    python scripts/balanced_training.py --dataset dataset1 --window 30

Results: reports/experiments/balanced_training/<dataset>/balanced_training.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.nested_cv import TRACKS, evaluate  # noqa: E402
from scripts.peripheral_error import BANDS  # noqa: E402
from src.config import CFG, load_config_from_yaml  # noqa: E402
from src.features.regression_matrix import cached_feature_matrix, load_unified_trials, stack_features  # noqa: E402
from src.models.classical_ml import build_xgb_regressor  # noqa: E402
from src.training.cv_splits import get_folds  # noqa: E402

BINS = 6          # per axis, over the screen
CLIP = 10.0       # a weight may be at most this many times the mean


def balance_weights(y: np.ndarray, train_idx: np.ndarray, alpha: float = 1.0,
                    bins: int = BINS, clip: float = CLIP) -> np.ndarray:
    """
    Inverse-density weights for the training windows, from a 2-D histogram of their target
    positions. Rare positions (the periphery) weigh more, common ones (the centre) less; the
    histogram uses the training rows only, so no test target influences the weights.
    `alpha` sets how far to go: 1.0 is full inverse density, 0.5 a square-root compromise,
    0.0 no weighting at all.
    """
    targets = y[train_idx]
    edges = [np.linspace(np.percentile(y[:, a], 1), np.percentile(y[:, a], 99), bins + 1) for a in (0, 1)]
    counts, _, _ = np.histogram2d(targets[:, 0], targets[:, 1], bins=edges)
    ix = np.clip(np.digitize(targets[:, 0], edges[0]) - 1, 0, bins - 1)
    iy = np.clip(np.digitize(targets[:, 1], edges[1]) - 1, 0, bins - 1)
    density = counts[ix, iy]
    weights = np.where(density > 0, 1.0 / np.maximum(density, 1.0) ** alpha, 0.0)
    weights = weights / weights.mean()
    return np.clip(weights, 0.0, clip)


def band_errors(y: np.ndarray, pred: np.ndarray) -> dict:
    """Fixation MAE per axis in each eccentricity band (same bands as peripheral_error.py)."""
    scale = [float(np.percentile(np.abs(y[:, a]), 98)) for a in (0, 1)]
    out = {}
    for a, axis in enumerate("hv"):
        error = np.abs(pred[:, a] - y[:, a])
        rows = {}
        for lo, hi, name in BANDS:
            upper = np.abs(y[:, a]) <= hi * scale[a] if hi == 1.0 else np.abs(y[:, a]) < hi * scale[a]
            band = (np.abs(y[:, a]) >= lo * scale[a]) & upper
            if band.any():
                rows[name] = round(float(error[band].mean()), 3)
        out[axis] = rows
    return out


def run(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, fixation: np.ndarray, alpha: float) -> dict:
    """Fixation-window training (the setting both datasets selected), optionally balanced."""
    pred = np.full_like(y, np.nan)
    t0 = time.time()
    for train_idx, test_idx in get_folds(subjects):
        train_idx = train_idx[fixation[train_idx]]
        weights = balance_weights(y, train_idx, alpha) if alpha else None
        model = build_xgb_regressor()
        model.fit(X[train_idx], y[train_idx], **({} if weights is None else {"sample_weight": weights}))
        pred[test_idx] = model.predict(X[test_idx])
    scored = fixation & np.isfinite(pred).all(axis=1)
    out = evaluate(y[scored], pred[scored], subjects[scored], fixation[scored])
    out["bands"] = band_errors(y[scored], pred[scored])
    out["runtime_sec"] = round(time.time() - t0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=["dataset1", "dataset2", "dataset3", "dataset4"])
    parser.add_argument("--window", type=float, default=30.0, help="drift-baseline window of the cached matrix")
    parser.add_argument("--track", default="realtime", choices=["realtime", "offline"])
    parser.add_argument("--xgb-device", default="cuda")
    args = parser.parse_args()

    root = CFG.paths.project_root
    # The nested run's own config (Dataset 3's includes head pose) and its track's drift baseline, so
    # the matrix is the one nested_cv.py built, found by fingerprint, never just whichever file
    # currently holds the name.
    nested = os.path.join(root, "reports", "experiments", "nested_cv", args.dataset, args.track,
                          "nested_cv_results.json")
    if not os.path.isfile(nested):
        raise SystemExit(f"{nested} not found; run scripts/nested_cv.py for {args.dataset} first.")
    with open(nested, encoding="utf-8") as f:
        config = os.path.join(root, json.load(f)["config"])
    load_config_from_yaml(config)
    CFG.cv.xgb_device = args.xgb_device
    pp = CFG.preprocessing
    pp.drift_removal_method, pp.baseline_causal = TRACKS[args.track]
    pp.baseline_window_sec = args.window
    matrix = cached_feature_matrix(os.path.join(root, "data", "processed_nested", args.dataset),
                                   f"{args.track}_{args.window:g}s", load_unified_trials())
    blocks = ["engineered", "context", "range"] + (["head"] if matrix.get("head", np.zeros((1, 0))).shape[1] else [])
    X = stack_features(matrix, blocks)
    y, subjects, fixation = matrix["y"].astype(np.float64), matrix["subject"], matrix["fixation"]

    results = {}
    for name, alpha in (("as_selected", 0.0), ("balanced_sqrt", 0.5), ("balanced_full", 1.0)):
        results[name] = run(X, y, subjects, fixation, alpha)
        r = results[name]
        print(f"{name:16s} fixation MAE {r['fixation_mae_h_deg']:.3f} / {r['fixation_mae_v_deg']:.3f} "
              f"| H bands {r['bands']['h']} | V bands {r['bands']['v']} ({r['runtime_sec']}s)", flush=True)

    out_dir = os.path.join(root, "reports", "experiments", "balanced_training", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "balanced_training.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"description": "the selected real-time setting with and without inverse-density "
                                  "weighting of training-window target positions",
                   "dataset": args.dataset, "track": args.track, "window_sec": args.window,
                   "config": config, "bins": BINS, "clip": CLIP, "xgb_device": CFG.cv.xgb_device,
                   "results": results}, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
