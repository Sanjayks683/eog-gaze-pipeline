"""
scripts/make_figures.py
=======================
Result figures from the saved JSON files (nothing is retrained):

  cross_dataset_fixation_mae.png  headline real-time fixation MAE per dataset (nested, z-score
                                  without re-centring) against the mean-angle baseline and the
                                  engineered-features-only reference of the significance tests
  known_start.png                 known-start errors per dataset, including the adopted state-space
                                  fusion, against the published methods
  per_subject_fixation_mae.png    each subject's fixation MAE, reference vs nested-selected model,
                                  raw Wilcoxon p and, for the primary tests, Holm-adjusted p
  range_stress_test.png           the range-feature model on Dataset 2 and 3 recordings with skewed
                                  gaze, re-centred z-score against the adopted one
  nested_cv_candidates_<dataset>.png  every nested-CV combination scored on the outer test folds

    python scripts/make_figures.py

Writes reports/figures/results/; a figure whose inputs are missing is skipped.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.nested_cv import HEADLINE_RUNS  # noqa: E402
from src.evaluation.known_start import PAPER_KNOWN_START  # noqa: E402

EXPERIMENTS = os.path.join(ROOT, "reports", "experiments")
OUT_DIR = os.path.join(ROOT, "reports", "figures", "results")
DATASETS = ("dataset1", "dataset2", "dataset3", "dataset4")
AXES = (("h", "horizontal"), ("v", "vertical"))


def _load(*parts):
    path = os.path.join(EXPERIMENTS, *parts)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _experiment(dataset: str, name: str):
    """Dataset 2 results live directly under reports/experiments/, the others under datasetN/."""
    return (name,) if dataset == "dataset2" else (dataset, name)


def _label(dataset: str) -> str:
    return f"Dataset {dataset[-1]}"


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _error_bars(means, sds) -> np.ndarray:
    """(2, n) error bars that stop at zero (an SD larger than the mean would cross it)."""
    means, sds = np.nan_to_num(np.asarray(means, dtype=float)), np.nan_to_num(np.asarray(sds, dtype=float))
    return np.vstack([np.minimum(sds, means), sds])


def _save(fig, name: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {os.path.join(OUT_DIR, name)}")


# The headline comparison: the mean-angle floor, the baseline-only candidate the significance tests
# use as reference, and the nested-selected model, the last two from the headline real-time run.
REFERENCE_CANDIDATE = "window=60s features=engineered train=all"
CROSS_DATASET_MODELS = ("Train-fold mean angle", "60 s robust line, engineered features only",
                        "Nested-selected (context + range; + head pose on Dataset 3)")


def _cross_dataset_rows(dataset: str) -> list:
    mean_angle = _load(*_experiment(dataset, "robustline60_causal"), "baseline_reg_mean.json")
    nested = _load("nested_cv", dataset, HEADLINE_RUNS["realtime"], "nested_cv_results.json")
    if not nested:
        return [mean_angle, None, None]
    return [mean_angle, nested["fixed_candidates"].get(REFERENCE_CANDIDATE), nested["nested_selected"]["fixation"]]


def cross_dataset_fixation_mae() -> None:
    results = {d: _cross_dataset_rows(d) for d in DATASETS}
    present = [d for d in DATASETS if results[d][2]]
    if not present:
        raise FileNotFoundError("no headline nested results")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x, width = np.arange(len(present)), 0.8 / len(CROSS_DATASET_MODELS)
    for ax, (key, name) in zip(axes, AXES):
        for i, label in enumerate(CROSS_DATASET_MODELS):
            rows = [results[d][i] or {} for d in present]
            means = [r.get(f"fixation_mae_{key}_deg", np.nan) for r in rows]
            sds = [r.get(f"fixation_mae_{key}_sd_deg", 0.0) for r in rows]
            ax.bar(x + (i - (len(CROSS_DATASET_MODELS) - 1) / 2) * width, means, width,
                   yerr=_error_bars(means, sds), capsize=2, label=label)
        ax.set_xticks(x, [_label(d) for d in present])
        ax.set_xlim(-0.5, len(present) - 0.5)
        ax.set_ylabel(f"{name} fixation MAE (deg)")
        ax.grid(axis="y", alpha=0.3)
    # Below the panels: inside, the legend covers Dataset 2's bars.
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(CROSS_DATASET_MODELS),
               fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Real-time cross-subject gaze estimation under nested cross-validation, z-score without "
                 "re-centring (5-fold; mean ± SD across subjects)")
    _save(fig, "cross_dataset_fixation_mae.png")


def known_start() -> None:
    results = {d: _load(*_experiment(d, "known_start"), "known_start_protocol.json") for d in DATASETS}
    fusion = {d: _load("known_start_fusion", d, "known_start_protocol.json") for d in DATASETS}
    if not any(results.values()):
        raise FileNotFoundError("no known-start results")
    ours = (("This pipeline: detected saccades", results, "saccades"),
            ("+ head rotation (Dataset 3)", results, "saccades_vor"),
            ("Fixed fusion with cross-subject XGBoost", fusion, "fused"),
            ("State-space fusion (adopted)", fusion, "kalman"))
    published_labels = (("Kalman", "Published: dual Kalman filter (+ VOR model on Dataset 3)"),
                        ("differencing", "Published: signal differencing"))
    n_bars = len(ours) + len(published_labels)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    x, width = np.arange(len(DATASETS)), 0.8 / n_bars
    offsets = (np.arange(n_bars) - (n_bars - 1) / 2) * width
    for row, (length, segment) in enumerate((("short", "short 1-2 s"), ("long", "long 32 s"))):
        for col, (key, name) in enumerate(AXES):
            ax = axes[row, col]
            for i, (label, source, estimator) in enumerate(ours):
                rows = [(source[d] or {}).get("same_subject", {}).get(f"{length}_{estimator}") for d in DATASETS]
                means = [r[f"excluded_mae_{key}_deg"] if r else np.nan for r in rows]
                sds = [r[f"excluded_mae_{key}_sd_deg"] if r else 0.0 for r in rows]
                ax.bar(x + offsets[i], means, width, yerr=_error_bars(means, sds), capsize=2, label=label)
            for i, (kind, label) in enumerate(published_labels, start=len(ours)):
                values = [np.nan] * len(DATASETS)
                for j, d in enumerate(DATASETS):
                    for method, segments, h, v, _ in PAPER_KNOWN_START.get(d, []):
                        if segments == segment and kind in method:
                            values[j] = h if key == "h" else v
                ax.bar(x + offsets[i], values, width, label=label, hatch="//", alpha=0.8)
            ax.set_xticks(x, [_label(d) for d in DATASETS])
            ax.set_xlim(-0.5, len(DATASETS) - 0.5)
            ax.set_title(f"{segment}, {name}")
            ax.set_ylabel("fixation MAE (deg)")
            ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Known-start task, same subject, outlier segments dropped (published results exist for "
                 "Datasets 2 and 3 only)")
    fig.tight_layout()
    # Below the panels: inside, the legend covers Dataset 3's error bars.
    fig.legend(*axes[1, 1].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    _save(fig, "known_start.png")


# The nested-selected model of each dataset against the baseline-only candidate: the comparisons
# the primary significance family is built from, plus Dataset 2's offline track.
PER_SUBJECT_PANELS = (("dataset1", "realtime"), ("dataset2", "realtime"), ("dataset2", "offline"),
                      ("dataset3", "realtime"), ("dataset4", "realtime"))


def per_subject_fixation_mae() -> None:
    stats = _load("statistics", "statistics.json")
    panels = [(d, k, stats[d][k]) for d, k in PER_SUBJECT_PANELS
              if stats and "per_subject_deg" in stats.get(d, {}).get(k, {})]
    if not panels:
        raise FileNotFoundError("statistics.json without per-subject values")
    fig, axes = plt.subplots(2, len(panels), figsize=(2.7 * len(panels), 6.5), squeeze=False)
    for j, (dataset, key, comparison) in enumerate(panels):
        per_subject = comparison["per_subject_deg"]
        for i, (axis, name) in enumerate(AXES):
            ax = axes[i, j]
            reference = np.array([per_subject[s]["reference"][i] for s in per_subject])
            model = np.array([per_subject[s]["model"][i] for s in per_subject])
            for a, b in zip(reference, model):
                ax.plot([0, 1], [a, b], marker="o", ms=3, alpha=0.7, color="tab:green" if b < a else "tab:red")
            ax.plot([0, 1], [reference.mean(), model.mean()], marker="s", lw=2.5, color="black")
            ax.set_xticks([0, 1], ["reference", "model"])
            ax.set_xlim(-0.3, 1.3)
            holm = comparison.get("wilcoxon_p_holm", {}).get(axis)
            note = (f"Holm {holm:.3f}" if holm >= 0.001 else "Holm < 0.001") if holm is not None else "secondary"
            # In the title, not on the axes, where it would cover the subjects' lines.
            title = f"{_p(comparison['wilcoxon_p'][axis])} ({note})"
            if i == 0:
                track = {"realtime": "real-time, nested", "offline": "offline, nested"}.get(key, key)
                title = f"{_label(dataset)}, {track}\n{title}"
            ax.set_title(title, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{name} fixation MAE (deg)")
    fig.suptitle("Per-subject fixation MAE: 60 s baseline with engineered features only (reference) vs the "
                 "nested-selected model; green = improved, black = mean.\nRaw two-sided Wilcoxon signed-rank p; "
                 "in brackets the Holm-adjusted p over the 8 primary real-time tests, or 'secondary' (not corrected)")
    fig.tight_layout()
    _save(fig, "per_subject_fixation_mae.png")


STRESS_LABELS = {"full": "full recording", "right": "right only", "top": "top only", "centre": "centre only"}


def range_stress_test() -> None:
    pairs = [(d, _load("range_stress_test", d, "range_stress_test.json"),
              _load("range_stress_test", d, "range_stress_test_no_recentre.json")) for d in ("dataset2", "dataset3")]
    pairs = [(d, before, after) for d, before, after in pairs if before and after]
    if not pairs:
        raise FileNotFoundError("no stress-test results in both arms")
    names = list(pairs[0][1]["scenarios"])

    def label(name):
        kind, _, skew = name.partition("_")
        if kind in ("random", "block"):
            return f"   {'random trials' if kind == 'random' else 'contiguous block'}, {skew} count"
        return STRESS_LABELS.get(name, name)

    fig, axes = plt.subplots(len(pairs), 2, figsize=(12, 5.0 * len(pairs)), sharey=True, squeeze=False)
    y = np.arange(len(names))[::-1]
    for row, (dataset, before, after) in enumerate(pairs):
        for ax, (key, name) in zip(axes[row], AXES):
            for offset, results, text in ((0.2, before, "re-centred z-score"), (-0.2, after, "without re-centring (adopted)")):
                ax.barh(y + offset, [results["scenarios"][n]["range"][f"fixation_mae_{key}_deg"] for n in names],
                        0.4, label=text)
            ax.set_yticks(y, [label(n) for n in names])
            ax.set_xlabel(f"{name} fixation MAE (deg)")
            ax.set_title(_label(dataset), fontsize=10)
            ax.grid(axis="x", alpha=0.3)
    axes[0, 0].legend()
    fig.suptitle("Test gaze covering only part of the screen: real-time XGBoost with context + range features, "
                 "weighted training, 60 s robust line")
    fig.tight_layout()
    _save(fig, "range_stress_test.png")


def nested_cv_candidates() -> None:
    if not [dataset for dataset in DATASETS if _nested_cv_figure(dataset)]:
        raise FileNotFoundError("no nested-CV results")


def _nested_cv_figure(dataset: str) -> bool:
    tracks = [(t, _load("nested_cv", dataset, HEADLINE_RUNS[t], "nested_cv_results.json")) for t in ("realtime", "offline")]
    tracks = [(t, r) for t, r in tracks if r]
    if not tracks:
        return False
    windows = ("30", "60", "120")
    # Dataset 3's search adds the head-pose feature set; the others have three.
    features = [f for f in ("engineered", "context", "range", "range+head")
                if any(f"features={f} " in c for c in tracks[0][1]["candidates"])]
    rows = [(f, tw) for f in features for tw in ("all", "weighted", "fixation")]
    fig, axes = plt.subplots(1, len(tracks), figsize=(6.5 * len(tracks), 1.7 + 0.55 * len(rows)), squeeze=False)
    for ax, (track, results) in zip(axes[0], tracks):
        name = lambda w, f, tw: f"window={w}s features={f} train={tw}"
        grid = np.array([[results["fixed_candidates"][name(w, f, tw)]["score_fixation"] for w in windows]
                         for f, tw in rows])
        picks = Counter(fold["selected"]["fixation"] for fold in results["folds"])
        image = ax.imshow(grid, cmap="viridis_r", aspect="auto")
        for i, (f, tw) in enumerate(rows):
            for j, w in enumerate(windows):
                n = picks.get(name(w, f, tw), 0)
                ax.text(j, i, f"{grid[i, j]:.2f}" + (f"\npicked {n}/{len(results['folds'])}" if n else ""),
                        ha="center", va="center", fontsize=7, color="white" if grid[i, j] > grid.mean() else "black")
        ax.set_xticks(range(len(windows)), [f"{w} s" for w in windows])
        ax.set_xlabel("drift-baseline window")
        label = {"engineered": "engineered", "context": "+ context", "range": "+ context + range",
                 "range+head": "+ context + range + head pose"}
        ax.set_yticks(range(len(rows)), [f"{label[f]}, {tw} windows" for f, tw in rows])
        ax.set_title(f"{_label(dataset)} {'real-time' if track == 'realtime' else 'offline'}: "
                     "mean H/V fixation MAE (deg)", fontsize=10)
        fig.colorbar(image, ax=ax, shrink=0.8)
    fig.suptitle("Nested cross-validation: every combination scored on the outer test folds, "
                 "and how often the inner loop picked it")
    fig.tight_layout()
    _save(fig, f"nested_cv_candidates_{dataset}.png")
    return True


def main() -> None:
    for figure in (cross_dataset_fixation_mae, known_start, per_subject_fixation_mae, range_stress_test,
                   nested_cv_candidates):
        try:
            figure()
        except (FileNotFoundError, KeyError) as e:
            print(f"skipped {figure.__name__}: {e}")


if __name__ == "__main__":
    main()
