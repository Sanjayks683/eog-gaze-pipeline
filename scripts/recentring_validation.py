"""
scripts/recentring_validation.py
================================
The analysis of docs/recentring_plan.md, exactly as pre-registered: the per-subject z-score
without its re-centring (preprocessing.zscore_recentre off, `--no-recentre`) against the current
pipeline.

  --check-reference  before the candidate run: do the committed real-time nested results still
                     reproduce under the current code with the switch at its default? For each
                     dataset the feature matrix of outer fold 0's selected candidate is rebuilt
                     and compared with the cache the run used, and that candidate is refit on
                     outer fold 0 and compared with its saved predictions. Writes
                     reference_check.json.
  (default)          after the run: compare and apply the decision rule. Writes validation.json.

Normal recordings: the nested-selected real-time model (inner fixation-MAE criterion) of
scripts/nested_cv.py; reference reports/experiments/nested_cv/<dataset>/realtime/, candidate
.../realtime_no_recentre/. Stress test: scripts/range_stress_test.py with range features;
range_stress_test.json against range_stress_test_no_recentre.json.

Rule (adopt only if all hold):
  1. Datasets 1, 3 and 4: on each axis, the mean per-subject change in fixation MAE
     (candidate - current) is at most +0.10 deg
  2. Dataset 3 stress test: in the right-only and in the top-only recordings, the mean
     per-subject improvement in fixation MAE (mean of H and V) exceeds 0.10 deg
Statistics, reported but not part of the rule: scripts/subject_statistics.compare (paired by
subject, two-sided Wilcoxon signed-rank tests, 95% bootstrap CIs, 10,000 resamples, seed 0) and
holm() over each confirmatory family — normal recordings (3 datasets x 2 axes, 6 tests) and the
stress test (2 scenarios, mean of H and V, 2 tests). Dataset 2 is development data: compared the
same way when its runs exist, raw p-values only, never part of the decision.

    python scripts/recentring_validation.py --check-reference
    python scripts/recentring_validation.py

Results: reports/experiments/recentring/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.subject_statistics import compare, holm  # noqa: E402
from src.config import CFG, _CONFIG_SECTIONS  # noqa: E402

CONFIRMATORY = ("dataset1", "dataset3", "dataset4")
DEVELOPMENT = ("dataset2",)
STRESS_CONFIRMATORY = ("dataset3",)
STRESS_DEVELOPMENT = ("dataset2",)
STRESS_SCENARIOS = ("right", "top")
STRESS_FEATURES = "range"
MARGIN_DEG = 0.10
REFERENCE, CANDIDATE = "realtime", "realtime_no_recentre"
# The configs of the committed real-time nested results (the "config" field of each file).
NESTED_CONFIGS = {"dataset1": "configs/dataset1_range_causal_weighted.yaml",
                  "dataset2": "configs/dataset2_range_causal_weighted.yaml",
                  "dataset3": "configs/dataset3_range_head_causal_weighted.yaml",
                  "dataset4": "configs/dataset4_range_causal_weighted.yaml"}
REPRODUCE_TOL_DEG = 1e-4
FEATURE_TOL = 1e-5


def _load(path: str):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def nested_path(root: str, dataset: str, label: str) -> str:
    return os.path.join(root, "reports", "experiments", "nested_cv", dataset, label, "nested_cv_results.json")


def stress_path(root: str, dataset: str, candidate: bool) -> str:
    name = "range_stress_test_no_recentre.json" if candidate else "range_stress_test.json"
    return os.path.join(root, "reports", "experiments", "range_stress_test", dataset, name)


def mean_change(model: dict, reference: dict) -> np.ndarray:
    """Unrounded mean over subjects of model - reference, per axis (positive = model worse)."""
    subjects = sorted(model)
    return np.mean([np.asarray(model[s], float) - np.asarray(reference[s], float) for s in subjects], axis=0)


def nested_summary(results: dict) -> dict:
    s = results["nested_selected"]["fixation"]
    return {"fixation_mae_deg": [round(s["fixation_mae_h_deg"], 3), round(s["fixation_mae_v_deg"], 3)],
            "rmse_deg": [round(s["rmse_h_deg"], 3), round(s["rmse_v_deg"], 3)],
            "selected_per_fold": [f["selected"]["fixation"] for f in results["folds"]],
            "rmse_criterion_fixation_mae_deg": [round(results["nested_selected"]["rmse"]["fixation_mae_h_deg"], 3),
                                                round(results["nested_selected"]["rmse"]["fixation_mae_v_deg"], 3)]}


def normal_comparison(reference: dict, candidate: dict) -> dict:
    """Nested-selected real-time fixation MAE per subject, candidate against reference."""
    ref = reference["nested_selected"]["fixation"]["fixation_mae_per_subject"]
    cand = candidate["nested_selected"]["fixation"]["fixation_mae_per_subject"]
    if sorted(ref) != sorted(cand):
        raise ValueError(f"subjects differ: {sorted(ref)} vs {sorted(cand)}")
    out = compare(cand, ref, "z-score without re-centring", "current z-score")
    out["worse_by_deg"] = [float(x) for x in mean_change(cand, ref)]
    out["reference_run"], out["candidate_run"] = nested_summary(reference), nested_summary(candidate)
    return out


def stress_comparison(reference: dict, candidate: dict) -> dict:
    """Every scenario of the stress test, range and context features, candidate against reference."""
    out = {}
    for scenario in reference["scenarios"]:
        if scenario not in candidate["scenarios"]:
            continue
        out[scenario] = {}
        for features in ("range", "context"):
            ref = reference["scenarios"][scenario][features]["fixation_mae_per_subject"]
            cand = candidate["scenarios"][scenario][features]["fixation_mae_per_subject"]
            c = compare(cand, ref, f"z-score without re-centring ({features})", f"current z-score ({features})")
            change = mean_change(cand, ref)
            c["worse_by_deg"] = [float(x) for x in change]
            c["improvement_mean_hv_deg"] = float(-change.mean())
            out[scenario][features] = c
    return out


def decide(normal: dict, stress: dict) -> dict:
    """The pre-registered rule. normal: dataset -> normal_comparison; stress: dataset -> stress_comparison."""
    criteria = {}
    for dataset in CONFIRMATORY:
        if dataset not in normal:
            raise ValueError(f"missing the confirmatory nested comparison for {dataset}")
        worse = normal[dataset]["worse_by_deg"]
        criteria[f"no_harm_{dataset}"] = {
            "rule": f"mean change on each axis <= +{MARGIN_DEG:.2f} deg (normal recordings, nested)",
            "worse_by_deg": worse, "met": bool(all(w <= MARGIN_DEG for w in worse))}
    for dataset in STRESS_CONFIRMATORY:
        if dataset not in stress:
            raise ValueError(f"missing the confirmatory stress test for {dataset}")
        for scenario in STRESS_SCENARIOS:
            gain = stress[dataset][scenario][STRESS_FEATURES]["improvement_mean_hv_deg"]
            criteria[f"stress_{dataset}_{scenario}"] = {
                "rule": f"mean improvement (mean of H and V) > {MARGIN_DEG:.2f} deg ({scenario} only, "
                        f"{STRESS_FEATURES} features)",
                "improvement_mean_hv_deg": gain, "met": bool(gain > MARGIN_DEG)}
    return {"criteria": criteria, "adopt": bool(all(c["met"] for c in criteria.values()))}


def families(normal: dict, stress: dict) -> dict:
    """Holm over each confirmatory family (scripts/subject_statistics.holm)."""
    normal_raw = {f"{d}/{axis}": normal[d]["wilcoxon_p"][axis] for d in CONFIRMATORY for axis in ("h", "v")}
    stress_raw = {f"{d}/{sc}/mean_hv": stress[d][sc][STRESS_FEATURES]["wilcoxon_p"]["mean_hv"]
                  for d in STRESS_CONFIRMATORY for sc in STRESS_SCENARIOS}
    out = {}
    for name, raw in (("normal_recordings", normal_raw), ("stress_test", stress_raw)):
        adjusted = holm(raw)
        out[name] = {"method": "Holm-Bonferroni", "n_tests": len(raw), "raw": raw, "adjusted": adjusted,
                     "significant_at_0.05": sorted(k for k, p in adjusted.items() if p < 0.05)}
    return out


def validate(root: str) -> dict:
    normal, stress, development = {}, {}, {}
    for dataset in CONFIRMATORY + DEVELOPMENT:
        ref, cand = _load(nested_path(root, dataset, REFERENCE)), _load(nested_path(root, dataset, CANDIDATE))
        if ref is None or cand is None:
            print(f"{dataset}: nested runs missing (reference {ref is not None}, candidate {cand is not None})")
            continue
        (normal if dataset in CONFIRMATORY else development)[dataset] = normal_comparison(ref, cand)
    for dataset in STRESS_CONFIRMATORY + STRESS_DEVELOPMENT:
        ref, cand = _load(stress_path(root, dataset, False)), _load(stress_path(root, dataset, True))
        if ref is None or cand is None:
            print(f"{dataset}: stress runs missing (reference {ref is not None}, candidate {cand is not None})")
            continue
        target = stress if dataset in STRESS_CONFIRMATORY else development.setdefault(f"{dataset}_stress", {})
        if dataset in STRESS_CONFIRMATORY:
            target[dataset] = stress_comparison(ref, cand)
        else:
            target.update(stress_comparison(ref, cand))
    decision = decide(normal, stress)
    return {"plan": "docs/recentring_plan.md", "margin_deg": MARGIN_DEG,
            "confirmatory": {"normal_recordings": normal, "stress_test": stress},
            "multiple_comparisons": families(normal, stress),
            "decision": decision,
            "development": development,
            "development_note": "Dataset 2 is development data already seen; never part of the decision."}


def _snapshot() -> dict:
    return {section: dict(vars(getattr(CFG, section))) for section in _CONFIG_SECTIONS}


def _restore(snapshot: dict) -> None:
    for section, values in snapshot.items():
        sub = getattr(CFG, section)
        for k, v in values.items():
            setattr(sub, k, v)


def _max_difference(rebuilt: dict, cached: dict) -> float:
    """Largest absolute difference between two feature matrices (inf if anything else differs)."""
    worst = 0.0
    for key, value in rebuilt.items():
        if key not in cached:
            if value.size:  # a block the older cache lacks counts only when it has columns
                return float("inf")
            continue
        other = cached[key]
        if value.shape != other.shape:
            return float("inf")
        if value.dtype.kind == "f":
            if not np.array_equal(np.isnan(value), np.isnan(other)):
                return float("inf")
            if value.size:
                worst = max(worst, float(np.nanmax(np.abs(value.astype(np.float64) - other))))
        elif not np.array_equal(value, other):
            return float("inf")
    return worst


def check_reference(root: str, datasets) -> dict:
    """
    Reproduce part of each committed real-time nested run with the switch at its default: rebuild
    the feature matrix of outer fold 0's selected candidate with the current code, compare it with
    the cached one the run used, and refit that candidate on outer fold 0. The cache fingerprints
    are recorded too, but a mismatch alone is not a failure: commit 832d9a2 widened what the
    fingerprint covers, so caches written before it no longer match even when their contents do.
    """
    from scripts.nested_cv import FEATURE_SETS, TRACKS, WINDOWS_SEC
    from src.config import load_config_from_yaml
    from src.features.regression_matrix import (build_feature_matrix, load_matrix, load_unified_trials,
                                                matrix_fingerprint, stack_features)
    from src.models.classical_ml import fit_predict_regression_fold
    from src.training.cv_splits import get_folds

    defaults, report = _snapshot(), {}
    for dataset in datasets:
        _restore(defaults)
        results = _load(nested_path(root, dataset, REFERENCE))
        load_config_from_yaml(os.path.join(root, results["config"]))
        assert CFG.preprocessing.zscore_recentre, "the reference check runs with the switch at its default"
        CFG.cv.xgb_device = results["xgb_device"]
        method, causal = TRACKS[REFERENCE]
        CFG.preprocessing.drift_removal_method, CFG.preprocessing.baseline_causal = method, causal
        cache_dir = os.path.join(root, "data", "processed_nested", dataset)
        trials = load_unified_trials()
        entry = {"config": results["config"], "fingerprints_match": {}}
        for w in WINDOWS_SEC:
            CFG.preprocessing.baseline_window_sec = w
            matched = load_matrix(os.path.join(cache_dir, f"{REFERENCE}_{w:g}s.npz"), matrix_fingerprint(trials))
            entry["fingerprints_match"][f"{w:g}s"] = matched is not None
            del matched

        name = results["folds"][0]["selected"]["fixation"]
        window, features, train = (part.split("=", 1)[1] for part in name.split())
        window = float(window.rstrip("s"))
        CFG.preprocessing.baseline_window_sec = window
        rebuilt = build_feature_matrix(trials)
        previous = load_matrix(os.path.join(cache_dir, f"{REFERENCE}_{window:g}s.npz"), None)
        entry["rebuild"] = {"window_sec": window,
                            "max_abs_diff_from_cache": _max_difference(rebuilt, previous) if previous else float("inf")}
        del previous
        y, subjects, fixation = rebuilt["y"].astype(np.float64), rebuilt["subject"], rebuilt["fixation"]
        tr, te = get_folds(subjects)[0]
        pred, _, kept = fit_predict_regression_fold(stack_features(rebuilt, FEATURE_SETS[features]), y, tr, te,
                                                    "xgb", False, fixation, train)
        with np.load(os.path.join(cache_dir, f"{REFERENCE}_predictions.npz")) as saved:
            index = [str(n) for n in saved["candidate_names"]].index(name)
            committed = saved[f"fixed_{index}"][kept]
        entry["refit"] = {"candidate": name, "fold": 0, "rows": int(len(kept)),
                          "max_abs_diff_deg": float(np.nanmax(np.abs(pred - committed)))}
        entry["reproduces"] = bool(entry["rebuild"]["max_abs_diff_from_cache"] <= FEATURE_TOL
                                   and entry["refit"]["max_abs_diff_deg"] <= REPRODUCE_TOL_DEG)
        report[dataset] = entry
        print(f"{dataset}: {entry}", flush=True)
    _restore(defaults)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check-reference", action="store_true")
    parser.add_argument("--datasets", nargs="+", default=list(CONFIRMATORY + DEVELOPMENT))
    args = parser.parse_args()
    root = CFG.paths.project_root
    out_dir = os.path.join(root, "reports", "experiments", "recentring")
    os.makedirs(out_dir, exist_ok=True)

    if args.check_reference:
        report = check_reference(root, args.datasets)
        path = os.path.join(out_dir, "reference_check.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"reference reproduces: {all(e['reproduces'] for e in report.values())}. Saved {path}")
        return

    results = validate(root)
    path = os.path.join(out_dir, "validation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    for dataset, c in results["confirmatory"]["normal_recordings"].items():
        print(f"{dataset} normal: current {c['reference_mean_deg']} -> no re-centring {c['model_mean_deg']}, "
              f"worse by {c['worse_by_deg']} (CI of improvement H {c['improvement_ci95_deg']['h']}, "
              f"V {c['improvement_ci95_deg']['v']}), improved {c['subjects_improved']}/{c['n_subjects']}, "
              f"Wilcoxon p H {c['wilcoxon_p']['h']:.4f} V {c['wilcoxon_p']['v']:.4f}")
    for dataset, scenarios in results["confirmatory"]["stress_test"].items():
        for scenario in ("full",) + STRESS_SCENARIOS:
            c = scenarios[scenario][STRESS_FEATURES]
            print(f"{dataset} stress {scenario}: current {c['reference_mean_deg']} -> {c['model_mean_deg']}, "
                  f"improvement (mean H, V) {c['improvement_mean_hv_deg']:+.3f}, improved {c['subjects_improved']}"
                  f"/{c['n_subjects']}, Wilcoxon p mean {c['wilcoxon_p']['mean_hv']:.4f}")
    for name, crit in results["decision"]["criteria"].items():
        print(f"{name}: {'met' if crit['met'] else 'NOT met'} ({crit['rule']})")
    print(f"decision: {'adopt' if results['decision']['adopt'] else 'do not adopt'}. Saved {path}")


if __name__ == "__main__":
    main()
