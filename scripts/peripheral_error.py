"""
scripts/peripheral_error.py
===========================
Where the error sits on the screen: fixation error by target eccentricity.

A single mean hides a strong pattern — targets near the centre are estimated far better
than peripheral ones — which matters for anyone deploying this, and for reading the
headline numbers honestly. This script needs no training: it reads the nested-CV
predictions saved by scripts/nested_cv.py (<track>_predictions.npz, the model selected
by fixation MAE) and scores the fixation windows by where their target was.

  * rings: |target| per axis in bands, so horizontal and vertical are read separately
  * the share of fixation windows in each band, since the bands are not equally populated
  * each subject's own centre-vs-periphery gap, to show it is not one or two people

    python scripts/peripheral_error.py

Results: reports/experiments/peripheral/peripheral_error.json and, with --figure,
reports/figures/results/peripheral_error.png.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CFG  # noqa: E402

DATASETS = ("dataset1", "dataset2", "dataset3", "dataset4")
TRACKS = ("realtime", "offline")
# Eccentricity bands as a fraction of each dataset's own 98th percentile |target|, so the
# same bands mean the same thing on screens of different size.
BANDS = ((0.0, 1 / 3, "centre"), (1 / 3, 2 / 3, "middle"), (2 / 3, 1.0, "periphery"))


def load_predictions(dataset: str, track: str) -> dict:
    path = os.path.join(CFG.paths.project_root, "data", "processed_nested", dataset,
                        f"{track}_predictions.npz")
    if not os.path.isfile(path):
        return None
    with np.load(path, allow_pickle=True) as f:
        return {"y": f["y"], "pred": f["selected_fixation"], "subject": f["subject"],
                "fixation": f["fixation"]}


def by_eccentricity(y: np.ndarray, pred: np.ndarray, subjects: np.ndarray) -> dict:
    """Mean |error| per axis in each eccentricity band, plus the per-subject centre/periphery gap."""
    out = {"axes": {}, "per_subject_gap_deg": {}}
    scale = [float(np.percentile(np.abs(y[:, a]), 98)) for a in (0, 1)]
    for a, axis in enumerate("hv"):
        error = np.abs(pred[:, a] - y[:, a])
        rows = []
        for lo, hi, name in BANDS:
            band = (np.abs(y[:, a]) >= lo * scale[a]) & (np.abs(y[:, a]) <= hi * scale[a] if hi == 1.0
                                                         else np.abs(y[:, a]) < hi * scale[a])
            if not band.any():
                continue
            rows.append({"band": name, "limits_deg": [round(lo * scale[a], 2), round(hi * scale[a], 2)],
                         "mae_deg": round(float(error[band].mean()), 3),
                         "share_of_windows": round(float(band.mean()), 3)})
        out["axes"][axis] = {"scale_deg": round(scale[a], 2), "bands": rows}

    centre = np.max(np.abs(y) / np.array(scale), axis=1) < 1 / 3
    periphery = np.max(np.abs(y) / np.array(scale), axis=1) >= 2 / 3
    for s in sorted(set(subjects.tolist())):
        rows = subjects == s
        if not (rows & centre).any() or not (rows & periphery).any():
            continue
        gap = [round(float(np.abs(pred[rows & periphery, a] - y[rows & periphery, a]).mean()
                           - np.abs(pred[rows & centre, a] - y[rows & centre, a]).mean()), 3)
               for a in (0, 1)]
        out["per_subject_gap_deg"][s] = gap
    gaps = np.array(list(out["per_subject_gap_deg"].values()))
    out["subjects_worse_at_periphery"] = {"h": int((gaps[:, 0] > 0).sum()), "v": int((gaps[:, 1] > 0).sum()),
                                          "of": len(gaps)}
    out["mean_gap_deg"] = [round(float(gaps[:, 0].mean()), 3), round(float(gaps[:, 1].mean()), 3)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--figure", action="store_true", help="also write the bar chart")
    args = parser.parse_args()

    results = {}
    for dataset in DATASETS:
        for track in TRACKS:
            data = load_predictions(dataset, track)
            if data is None:
                print(f"missing predictions for {dataset} {track}; skipping")
                continue
            keep = data["fixation"] & np.isfinite(data["pred"]).all(axis=1)
            results.setdefault(dataset, {})[track] = by_eccentricity(
                data["y"][keep], data["pred"][keep], data["subject"][keep])

    out_dir = os.path.join(CFG.paths.project_root, "reports", "experiments", "peripheral")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "peripheral_error.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"description": "fixation MAE by target eccentricity, from the nested-CV "
                                  "predictions selected by fixation MAE", "bands": [b[2] for b in BANDS],
                   "results": results}, f, indent=2)

    for dataset, tracks in results.items():
        for track, r in tracks.items():
            parts = []
            for axis in "hv":
                bands = {b["band"]: b["mae_deg"] for b in r["axes"][axis]["bands"]}
                parts.append(f"{axis.upper()} " + " -> ".join(f"{bands.get(n, float('nan')):.2f}"
                                                              for n in ("centre", "middle", "periphery")))
            worse = r["subjects_worse_at_periphery"]
            print(f"{dataset} {track:9s} {' | '.join(parts)} | mean gap {r['mean_gap_deg']} deg "
                  f"| worse at periphery {worse['h']}/{worse['of']} H, {worse['v']}/{worse['of']} V")
    print(f"Saved {path}")

    if args.figure:
        from scripts.make_figures import peripheral_error_figure
        peripheral_error_figure()


if __name__ == "__main__":
    main()
