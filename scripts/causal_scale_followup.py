"""One exploratory GPU evaluation of a 200-second causal scale, with frozen configurations.

See docs/improvement_evaluation.md. Models are refitted using the same outer-training subjects;
configuration choices come exclusively from the original causal run's inner folds. This is
not a fresh nested search under the new scaling and does not replace earlier headline scores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.causal_validation import parse_candidate, warmup
from scripts.nested_cv import CAUSAL_SWITCHES, FEATURE_SETS, evaluate
from scripts.recentring_validation import _restore, _snapshot
from scripts.subject_statistics import compare
from src.config import CFG, load_config_from_yaml
from src.features.regression_matrix import cached_feature_matrix, load_unified_trials, stack_features
from src.models.classical_ml import fit_predict_regression_fold
from src.training.cv_splits import get_folds

DATASETS = ("dataset1", "dataset2", "dataset3", "dataset4")
REFERENCE = "realtime_no_recentre_causal"
FREEZE_SEC = 200.0


def check_window_alignment(reference: dict, candidate: dict, require_starts: bool = True) -> None:
    keys = ("y", "subject", "fixation") + (("window_start",) if require_starts else ())
    for key in keys:
        if not np.array_equal(reference[key], candidate[key]):
            raise ValueError(f"Normalization changed the evaluated window alignment: {key}")


def completed_result(root: Path, dataset: str, device: str):
    """Resume only a completed, matching experiment whose predictions reproduce its report."""
    path = root / "reports/experiments/causal_scale200" / dataset / "results.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if (result.get("dataset") != dataset or result.get("xgb_device") != device
            or result.get("scale_freeze_sec") != FREEZE_SEC):
        raise ValueError("Completed run settings do not match the requested experiment.")
    source = json.loads((root / "reports/experiments/nested_cv" / dataset / REFERENCE /
                         "nested_cv_results.json").read_text())
    expected = [f["selected"]["fixation"] for f in source["folds"]]
    if [f["configuration"] for f in result["folds"]] != expected:
        raise ValueError("Completed run used different frozen configurations.")
    with np.load(root / "data/processed_causal_scale200" / dataset / "predictions.npz",
                 allow_pickle=False) as f:
        saved = {k: f[k] for k in ("y", "subject", "fixation", "window_start", "selected_fixation")}
    with np.load(root / "data/processed_nested" / dataset / f"{REFERENCE}_predictions.npz",
                 allow_pickle=False) as f:
        reference = {k: f[k] for k in ("y", "subject", "fixation", "window_start")}
    check_window_alignment(reference, saved)
    scores = evaluate(saved["y"], saved["selected_fixation"], saved["subject"], saved["fixation"])
    for axis in ("h", "v"):
        for key in (f"fixation_mae_{axis}_deg", f"rmse_{axis}_deg"):
            if not np.isclose(scores[key], result["metrics"][key], rtol=0, atol=1e-9):
                raise ValueError("Completed experiment predictions do not reproduce its scores.")
        key = f"fixation_mae_{axis}_deg"
        if not np.isclose(source["nested_selected"]["fixation"][key],
                          result["reference_metrics"][key], rtol=0, atol=1e-9):
            raise ValueError("Completed run used a different reference.")
    print(f"{dataset}: verified completed experiment; resuming without a refit", flush=True)
    return result


def run_one(root: Path, dataset: str, device: str) -> dict:
    path = root / "reports/experiments/nested_cv" / dataset / REFERENCE / "nested_cv_results.json"
    report = json.loads(path.read_text())
    load_config_from_yaml(str(root / report["config"]))
    CFG.cv.xgb_device = device
    pp = CFG.preprocessing
    pp.zscore_recentre = False
    pp.drift_removal_method, pp.baseline_causal = "robust_line", True
    for name in CAUSAL_SWITCHES:
        setattr(pp, name, True)
    pp.zscore_causal_sec = FREEZE_SEC
    cache_dir = root / "data/processed_nested" / dataset
    with np.load(cache_dir / f"{REFERENCE}_predictions.npz", allow_pickle=False) as f:
        reference = {key: f[key] for key in ("y", "subject", "fixation", "window_start", "selected_fixation")}
    with np.load(cache_dir / "realtime_no_recentre_predictions.npz", allow_pickle=False) as f:
        headline = {key: f[key] for key in ("y", "subject", "fixation", "selected_fixation")}
    # Legacy headline archives predate window_start; their labels, subjects and fixation flags
    # still identify the unchanged window sequence. New feature matrices must match starts too.
    check_window_alignment(reference, headline, require_starts=False)
    trials = load_unified_trials()
    selected = [parse_candidate(f["selected"]["fixation"]) for f in report["folds"]]
    matrices = {}
    for window in sorted({c[0] for c in selected}):
        pp.baseline_window_sec = window
        matrix = cached_feature_matrix(str(cache_dir), f"causal_scale200_{window:g}s", trials)
        check_window_alignment(reference, matrix)
        matrices[window] = matrix
    y, subjects, fixation = (reference[k] for k in ("y", "subject", "fixation"))
    pred = np.full_like(y, np.nan, dtype=float)
    folds = list(get_folds(subjects))
    if len(folds) != len(selected):
        raise ValueError("Outer fold count differs from the saved selection.")
    choices = []
    for i, ((train, test), (window, features, training)) in enumerate(zip(folds, selected)):
        if sorted(set(subjects[test].tolist())) != report["folds"][i]["test_subjects"]:
            raise ValueError("Outer-test subjects differ from the source run.")
        X = stack_features(matrices[window], FEATURE_SETS[features])
        p, _, kept = fit_predict_regression_fold(X, y, train, test, "xgb", False, fixation, training)
        pred[kept] = p
        choices.append({"fold": i, "test_subjects": report["folds"][i]["test_subjects"],
                        "configuration": report["folds"][i]["selected"]["fixation"]})
        print(f"{dataset} scale200 fold {i + 1}/{len(folds)} finished", flush=True)
    if not np.array_equal(np.isfinite(pred), np.isfinite(reference["selected_fixation"])):
        raise ValueError("Candidate and reference must score identical windows.")
    metrics = evaluate(y, pred, subjects, fixation)
    ref_metrics = evaluate(y, reference["selected_fixation"], subjects, fixation)
    headline_metrics = evaluate(y, headline["selected_fixation"], subjects, fixation)
    for axis in ("h", "v"):
        key = f"fixation_mae_{axis}_deg"
        if not np.isclose(ref_metrics[key], report["nested_selected"]["fixation"][key], rtol=0, atol=1e-9):
            raise ValueError("The causal source predictions do not reproduce the source report.")
    result = {
        "plan": "docs/improvement_evaluation.md", "dataset": dataset, "xgb_device": device,
        "scale_freeze_sec": FREEZE_SEC, "reference_scale_freeze_sec": 100.0,
        "evidence_status": "exploratory; original inner-selected configurations frozen, not a new nested search",
        "metrics": metrics, "reference_metrics": ref_metrics, "headline_metrics": headline_metrics,
        "comparisons": {
            "causal_100s": compare(metrics["fixation_mae_per_subject"], ref_metrics["fixation_mae_per_subject"],
                                   "causal scale 200 s", "causal scale 100 s"),
            "retrospective_headline": compare(metrics["fixation_mae_per_subject"],
                                               headline_metrics["fixation_mae_per_subject"],
                                               "causal scale 200 s", "retrospective headline"),
        }, "folds": choices,
    }
    candidate = {**reference, "selected_fixation": pred}
    result["warmup"] = warmup(reference, candidate, FREEZE_SEC)
    out = root / "reports/experiments/causal_scale200" / dataset
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    pred_dir = root / "data/processed_causal_scale200" / dataset
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez(pred_dir / "predictions.npz", y=y, subject=subjects, fixation=fixation,
             window_start=reference["window_start"], selected_fixation=pred)
    print(f"{dataset}: {result['comparisons']['causal_100s']['reference_mean_deg']} -> "
          f"{result['comparisons']['causal_100s']['model_mean_deg']}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--xgb-device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="verify and reuse completed dataset runs")
    args = parser.parse_args()
    root, defaults = Path(__file__).resolve().parents[1], _snapshot()
    results = {}
    try:
        for dataset in args.datasets:
            _restore(defaults)
            saved = completed_result(root, dataset, args.xgb_device) if args.resume else None
            results[dataset] = saved if saved is not None else run_one(root, dataset, args.xgb_device)
    finally:
        _restore(defaults)
    differences = np.array([[r["metrics"][f"fixation_mae_{axis}_deg"] -
                             r["reference_metrics"][f"fixation_mae_{axis}_deg"] for axis in ("h", "v")]
                            for r in results.values()])
    summary = {
        "plan": "docs/improvement_evaluation.md",
        "evidence_status": "exploratory; no automatic headline replacement",
        "decision": {
            "rule": "No axis worsens by more than 0.10 deg relative to the causal reference; mean error improves.",
            "retain_optional_candidate": bool(set(results) == set(DATASETS)
                                               and np.all(differences <= 0.10) and differences.mean() < 0),
            "dataset_balanced_mean_improvement_deg": float(-differences.mean()),
        },
        "results": {d: {"comparisons": r["comparisons"], "metrics": r["metrics"],
                        "reference_metrics": r["reference_metrics"]} for d, r in results.items()},
    }
    name = "summary.json" if set(results) == set(DATASETS) else "summary_" + "_".join(results) + ".json"
    out = root / "reports/experiments/causal_scale200" / name
    out.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary["decision"]), flush=True)


if __name__ == "__main__":
    main()
