"""
scripts/subject_statistics.py
======================
Per-subject significance tests and confidence intervals for the main regression
results, on fixation MAE: two-sided Wilcoxon signed-rank tests paired by subject, and
95% bootstrap confidence intervals of the mean over subjects (10,000 resamples).

- Every dataset, both tracks: the nested-selected model from scripts/nested_cv.py
  (selected by fixation MAE) against the baseline-only candidate of the same track
  (60 s baseline, engineered features, all windows). Both sides come from the saved
  nested results of the headline run (nested_cv.HEADLINE_RUNS: the real-time track
  without re-centring, docs/recentring_plan.md), so these tests always describe the
  current headline models.
- With --refit: the older fixed-setting comparisons for Datasets 1, 3 and 4 as well
  (context + range, weighted and fixation-only training, refit on the GPU from the
  dataset{1,3,4}_range_causal_weighted configs), stored under "<dataset>_fixed".
  Without it, any such entries already in statistics.json are carried forward.

Each comparison also stores both models' per-subject values, for the figures.

Multiple comparisons: the primary family is PRIMARY_FAMILY — one comparison per
dataset (the real-time context + range model against engineered features only) on
each axis, 8 tests. Those p-values are reported Holm-adjusted as well as raw, in
"multiple_comparisons" and as "wilcoxon_p_holm" inside each primary comparison. The
other comparisons here (the offline track, fixation-only training, the within-subject
variants) are secondary: raw p-values only, and they should be read as exploratory.

    python scripts/subject_statistics.py

Results: reports/experiments/statistics/statistics.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.nested_cv import HEADLINE_RUNS, evaluate  # noqa: E402
from src.config import CFG, load_config_from_yaml  # noqa: E402
from src.data.datasets import load_processed  # noqa: E402
from src.features.engineered import extract_features_batch  # noqa: E402
from src.models.classical_ml import fit_predict_regression_fold  # noqa: E402
from src.training.cv_splits import load_folds  # noqa: E402

REFERENCE = "window=60s features=engineered train=all"
N_BOOT = 10_000
# Primary comparisons (dataset, comparison key): the headline real-time model of each
# dataset against engineered features only. Both axes of each count as one test.
PRIMARY_FAMILY = (("dataset1", "realtime"), ("dataset2", "realtime"),
                  ("dataset3", "realtime"), ("dataset4", "realtime"))


def holm(pvalues: dict) -> dict:
    """Holm-Bonferroni step-down adjusted p-values (monotone, capped at 1)."""
    ordered = sorted(pvalues.items(), key=lambda kv: kv[1])
    n, adjusted, running = len(ordered), {}, 0.0
    for i, (key, p) in enumerate(ordered):
        running = max(running, min(1.0, (n - i) * p))
        adjusted[key] = running
    return adjusted


def compare(model: dict, reference: dict, model_name: str, reference_name: str, seed: int = 0) -> dict:
    """Paired per-subject comparison of fixation MAE (lower is better)."""
    subjects = sorted(model)
    if not subjects or set(subjects) != set(reference):
        raise ValueError("Paired comparisons require the same nonempty set of subjects.")
    m = np.array([model[s] for s in subjects])
    r = np.array([reference[s] for s in subjects])
    rng = np.random.RandomState(seed)
    resample = rng.randint(0, len(m), size=(N_BOOT, len(m)))  # same subjects for model and reference
    boot, boot_diff = m[resample].mean(axis=1), (r - m)[resample].mean(axis=1)

    def ci(samples):
        return {"h": np.percentile(samples[:, 0], [2.5, 97.5]).round(3).tolist(),
                "v": np.percentile(samples[:, 1], [2.5, 97.5]).round(3).tolist()}

    out = {"model": model_name, "reference": reference_name, "n_subjects": len(subjects),
           "model_mean_deg": m.mean(axis=0).round(3).tolist(), "reference_mean_deg": r.mean(axis=0).round(3).tolist(),
           "model_ci95_deg": ci(boot),
           "improvement_deg": (r - m).mean(axis=0).round(3).tolist(),
           "improvement_ci95_deg": ci(boot_diff),
           "subjects_improved": {"h": int((m[:, 0] < r[:, 0]).sum()), "v": int((m[:, 1] < r[:, 1]).sum())},
           "per_subject_deg": {s: {"model": [round(float(x), 4) for x in model[s]],
                                   "reference": [round(float(x), 4) for x in reference[s]]} for s in subjects},
           "wilcoxon_p": {}}
    for axis, (a, b) in {"h": (m[:, 0], r[:, 0]), "v": (m[:, 1], r[:, 1]),
                         "mean_hv": (m.mean(axis=1), r.mean(axis=1))}.items():
        out["wilcoxon_p"][axis] = (1.0 if np.array_equal(a, b) else
                                  float(wilcoxon(a, b, alternative="two-sided").pvalue))
    return out


def nested_dataset(root: str, dataset: str) -> dict:
    """The nested-selected model against the baseline-only candidate, per track."""
    out = {}
    for track in ("realtime", "offline"):
        path = os.path.join(root, "reports", "experiments", "nested_cv", dataset, HEADLINE_RUNS[track],
                            "nested_cv_results.json")
        if not os.path.isfile(path):
            print(f"missing {path}; skipping {dataset} {track}")
            continue
        r = json.load(open(path))
        out[track] = compare(r["nested_selected"]["fixation"]["fixation_mae_per_subject"],
                             r["fixed_candidates"][REFERENCE]["fixation_mae_per_subject"],
                             f"nested-selected ({track})", f"{REFERENCE} ({track})")
    return out


def dataset2_within_subject(root: str) -> dict:
    """Paired tests for scripts/within_subject.py: each training variant against cross-subject training."""
    path = os.path.join(root, "reports", "experiments", "within_subject", "dataset2", "within_subject.json")
    if not os.path.isfile(path):
        print(f"missing {path}; skipping the within-subject comparisons")
        return {}
    r = json.load(open(path))["results"]
    cross = r["cross_subject"]["fixation_mae_per_subject"]
    return {
        "adapted_vs_cross": compare(r["adapted"]["fixation_mae_per_subject"], cross,
                                    "adapted (other subjects + own fit part)", "cross subject"),
        "within_vs_cross": compare(r["within_subject"]["fixation_mae_per_subject"], cross,
                                   "within subject (own fit part only)", "cross subject"),
    }


def refit_dataset(root: str, dataset: str) -> dict:
    load_config_from_yaml(os.path.join(root, "configs", f"{dataset}_range_causal_weighted.yaml"))
    CFG.cv.xgb_device = "cuda"
    X, y, meta = load_processed("regression")
    ctx, _, _ = load_processed("context")
    folds, _ = load_folds()
    cache = os.path.join(root, "data", "processed_nested", dataset, "statistics_engineered.npy")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if os.path.isfile(cache):
        eng = np.load(cache)
    else:
        eng = extract_features_batch(X, fs=meta[0]["fs"], channel_names=meta[0]["channel_names"]).astype(np.float32)
        np.save(cache, eng)
    n_ch = len(meta[0]["channel_names"])
    n_basic = (len(CFG.preprocessing.context_baselines) + len(CFG.preprocessing.context_lags_sec)) * n_ch
    features = {"engineered": eng, "range": np.hstack([eng, ctx]).astype(np.float32)}
    subjects = np.array([m["subject_id"] for m in meta])
    fixation = np.array([bool(m["is_fixation"]) for m in meta])
    y = y.astype(np.float64)

    def per_subject(feature_set, train_windows):
        pred = np.full_like(y, np.nan)
        for tr, te in folds:
            p, _, kept = fit_predict_regression_fold(features[feature_set], y, tr, te, "xgb", False,
                                                     fixation, train_windows)
            pred[kept] = p
        return evaluate(y, pred, subjects, fixation)["fixation_mae_per_subject"]

    assert ctx.shape[1] > n_basic, "expected range features in the context matrix"
    reference = per_subject("engineered", "all")
    return {
        "range_weighted": compare(per_subject("range", "weighted"), reference,
                                  "context + range, weighted", "engineered, all windows"),
        "range_fixation": compare(per_subject("range", "fixation"), reference,
                                  "context + range, fixation windows only", "engineered, all windows"),
    }


def correct_primary_family(results: dict) -> dict:
    """Holm-adjust the PRIMARY_FAMILY p-values (both axes) and store them in each comparison."""
    raw = {}
    for dataset, key in PRIMARY_FAMILY:
        comparison = results.get(dataset, {}).get(key)
        if comparison is None:
            print(f"missing primary comparison {dataset}/{key}; it is left out of the family")
            continue
        for axis in ("h", "v"):
            raw[f"{dataset}/{key}/{axis}"] = comparison["wilcoxon_p"][axis]
    if not raw:
        return {}
    adjusted = holm(raw)
    for dataset, key in PRIMARY_FAMILY:
        comparison = results.get(dataset, {}).get(key)
        if comparison is not None:
            comparison["wilcoxon_p_holm"] = {axis: adjusted[f"{dataset}/{key}/{axis}"] for axis in ("h", "v")}
    return {
        "method": "Holm-Bonferroni",
        "family": "one comparison per dataset (real-time context + range vs engineered features only), "
                  "both axes: 8 tests. Every other comparison in this file is secondary and reported raw.",
        "n_tests": len(raw),
        "raw": raw,
        "adjusted": adjusted,
        "significant_at_0.05": sorted(k for k, p in adjusted.items() if p < 0.05),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--refit", action="store_true",
                        help="also refit the older fixed-setting models of Datasets 1, 3 and 4 on the GPU "
                             "(stored as <dataset>_fixed); without it those entries are carried forward")
    args = parser.parse_args()

    root = CFG.paths.project_root
    out_dir = os.path.join(root, "reports", "experiments", "statistics")
    path = os.path.join(out_dir, "statistics.json")
    saved = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)

    # The nested comparisons come from the saved nested predictions, so they always describe the
    # current headline models and need no retraining.
    results = {dataset: nested_dataset(root, dataset)
               for dataset in ("dataset1", "dataset2", "dataset3", "dataset4")}
    results["dataset2_within_subject"] = dataset2_within_subject(root)
    for dataset in ("dataset1", "dataset3", "dataset4"):
        key = f"{dataset}_fixed"
        if args.refit:
            results[key] = refit_dataset(root, dataset)
        elif key in saved or dataset in saved:
            carried = saved.get(key) or saved[dataset]
            for c in carried.values():
                c.pop("wilcoxon_p_holm", None)  # the family changed; only the primary tests carry one
            results[key] = carried
    results["multiple_comparisons"] = correct_primary_family(results)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "statistics.json"), "w") as f:
        json.dump(results, f, indent=2)
    for dataset, comparisons in results.items():
        if dataset == "multiple_comparisons":
            continue
        for key, c in comparisons.items():
            print(f"{dataset} {key}: {c['model']} {c['model_mean_deg']} (95% CI H {c['model_ci95_deg']['h']}, "
                  f"V {c['model_ci95_deg']['v']}) vs {c['reference']} {c['reference_mean_deg']} | "
                  f"Wilcoxon p H {c['wilcoxon_p']['h']:.4f}, V {c['wilcoxon_p']['v']:.4f}, "
                  f"mean {c['wilcoxon_p']['mean_hv']:.4f} | improved {c['subjects_improved']}/{c['n_subjects']}")
    family = results.get("multiple_comparisons") or {}
    for key, p in sorted((family.get("adjusted") or {}).items()):
        print(f"primary {key}: raw p {family['raw'][key]:.4f} -> Holm p {p:.4f}{'' if p < 0.05 else '  (not significant)'}")
    print(f"Saved {os.path.join(out_dir, 'statistics.json')}")


if __name__ == "__main__":
    main()
