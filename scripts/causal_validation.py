"""
scripts/causal_validation.py
============================
The analysis of docs/causal_plan.md, exactly as pre-registered: the fully causal real-time
pipeline (preprocessing.lowpass_causal, zscore_causal and notch_causal on; scripts/nested_cv.py
--causal) against the adopted real-time pipeline (--no-recentre, the three switches at their
defaults).

  --check-reference  before the candidate run, switches at their defaults: do the feature caches
                     of the reference run still match by fingerprint, and does a feature matrix
                     rebuilt with the current code equal the cached one exactly? Also records how
                     often the notch is applied (whole-recording and past-only decisions) and how
                     the past-only scale compares with the first-10% one. Writes
                     reference_check.json.
  --attribution      after the candidate run, exploratory: the reference run's most often selected
                     candidate scored on the outer folds with only the low-pass, or only the z-score,
                     made causal. Writes attribution.json.
  (default)          after the run: compare, apply the decision rule, the warm-up analysis (error
                     against time since recording start) and the low-pass filter's group delay.
                     Writes validation.json.

Primary measure: per subject, the real-time 5-fold cross-subject fixation MAE of the
nested-selected model (inner fixation-MAE criterion, nested_selected.fixation, the headline),
H and V. Reference reports/experiments/nested_cv/<dataset>/realtime_no_recentre/, candidate
.../realtime_no_recentre_causal/.

Rule (adopt the causal pipeline as the real-time headline only if it holds): on each of
Datasets 1, 3 and 4 and each axis, the mean per-subject change in fixation MAE (causal -
current) is at most +0.10 deg. Otherwise the cost is reported and both pipelines are kept,
the current one as the headline. Statistics, reported but not part of the rule:
scripts/subject_statistics.compare (paired by subject, two-sided Wilcoxon signed-rank tests,
95% bootstrap CIs, 10,000 resamples, seed 0) and holm() over the confirmatory family (3
datasets x 2 axes, 6 tests). Dataset 2 is development data: compared the same way, raw
p-values only, never part of the decision.

    python scripts/causal_validation.py --check-reference
    python scripts/causal_validation.py --attribution
    python scripts/causal_validation.py

Results: reports/experiments/causal/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
from scipy import signal as sp_signal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.nested_cv import CAUSAL_SWITCHES, evaluate  # noqa: E402
from scripts.recentring_validation import _load, _max_difference, _restore, _snapshot, mean_change, nested_summary  # noqa: E402
from scripts.subject_statistics import compare, holm  # noqa: E402
from src.config import CFG, window_samples  # noqa: E402

CONFIRMATORY = ("dataset1", "dataset3", "dataset4")
DEVELOPMENT = ("dataset2",)
MARGIN_DEG = 0.10
FLOAT_TOL = 1e-9  # a change of exactly the margin is allowed, whatever its last floating-point digit
REFERENCE, CANDIDATE = "realtime_no_recentre", "realtime_no_recentre_causal"
FS = 256.0  # every dataset (CFG.data.fs_hz_by_dataset)
# Warm-up analysis: windows binned by the time their end lies after the recording's start (s).
WARMUP_EDGES_SEC = (0.0, 10.0, 30.0, 60.0, 100.0, 200.0, np.inf)
REPRODUCE_TOL_DEG = 1e-9
SCALE_CHECK_SEC = (10.0, 30.0, 60.0, 100.0)


def nested_path(root: str, dataset: str, label: str) -> str:
    return os.path.join(root, "reports", "experiments", "nested_cv", dataset, label, "nested_cv_results.json")


def predictions_path(root: str, dataset: str, label: str) -> str:
    return os.path.join(root, "data", "processed_nested", dataset, f"{label}_predictions.npz")


def parse_candidate(name: str):
    """'window=30s features=range train=fixation' -> (30.0, 'range', 'fixation')."""
    window, features, train = (part.split("=", 1)[1] for part in name.split())
    return float(window.rstrip("s")), features, train


# --- the comparison and the rule -------------------------------------------------------------

def normal_comparison(reference: dict, candidate: dict) -> dict:
    """Nested-selected real-time fixation MAE per subject, causal against current."""
    ref = reference["nested_selected"]["fixation"]["fixation_mae_per_subject"]
    cand = candidate["nested_selected"]["fixation"]["fixation_mae_per_subject"]
    if sorted(ref) != sorted(cand):
        raise ValueError(f"subjects differ: {sorted(ref)} vs {sorted(cand)}")
    out = compare(cand, ref, "fully causal preprocessing", "current real-time preprocessing")
    out["worse_by_deg"] = [float(x) for x in mean_change(cand, ref)]
    out["subjects_worse_by_more_than_margin"] = {
        axis: int(sum(cand[s][i] - ref[s][i] > MARGIN_DEG for s in ref)) for i, axis in enumerate(("h", "v"))}
    out["reference_run"], out["candidate_run"] = nested_summary(reference), nested_summary(candidate)
    return out


def fixed_candidate_changes(reference: dict, candidate: dict) -> dict:
    """Change in mean fixation MAE (causal - current) of every fixed candidate scored on the outer folds."""
    changes = {name: [candidate["fixed_candidates"][name]["fixation_mae_h_deg"] - r["fixation_mae_h_deg"],
                      candidate["fixed_candidates"][name]["fixation_mae_v_deg"] - r["fixation_mae_v_deg"]]
               for name, r in reference["fixed_candidates"].items() if name in candidate["fixed_candidates"]}
    values = np.array(list(changes.values()))
    return {"n_candidates": len(changes),
            "median_deg": np.median(values, axis=0).round(3).tolist(),
            "min_deg": values.min(axis=0).round(3).tolist(), "max_deg": values.max(axis=0).round(3).tolist(),
            "per_candidate_deg": {n: [round(float(h), 4), round(float(v), 4)] for n, (h, v) in changes.items()}}


def decide(normal: dict) -> dict:
    """The pre-registered rule. normal: dataset -> normal_comparison."""
    criteria = {}
    for dataset in CONFIRMATORY:
        if dataset not in normal:
            raise ValueError(f"missing the confirmatory nested comparison for {dataset}")
        worse = normal[dataset]["worse_by_deg"]
        criteria[f"no_more_than_margin_worse_{dataset}"] = {
            "rule": f"mean change on each axis <= +{MARGIN_DEG:.2f} deg (nested real-time fixation MAE)",
            "worse_by_deg": worse, "met": bool(all(w <= MARGIN_DEG + FLOAT_TOL for w in worse))}
    adopt = bool(all(c["met"] for c in criteria.values()))
    return {"criteria": criteria, "adopt": adopt,
            "outcome": ("adopt the fully causal pipeline as the real-time headline" if adopt else
                        "keep both: the current pipeline stays the headline and the causal one is reported "
                        "beside it with its cost")}


def family(normal: dict) -> dict:
    """Holm over the confirmatory family (scripts/subject_statistics.holm)."""
    raw = {f"{d}/{axis}": normal[d]["wilcoxon_p"][axis] for d in CONFIRMATORY for axis in ("h", "v")}
    adjusted = holm(raw)
    return {"method": "Holm-Bonferroni", "n_tests": len(raw), "raw": raw, "adjusted": adjusted,
            "significant_at_0.05": sorted(k for k, p in adjusted.items() if p < 0.05)}


# --- the warm-up analysis and the filter delay -----------------------------------------------

def load_predictions(path: str) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in ("y", "subject", "fixation", "selected_fixation") +
                (("window_start",) if "window_start" in f.files else ())}


def check_predictions(saved: dict, results: dict) -> float:
    """Largest difference between the per-subject MAE of the saved predictions and the results file."""
    scored = evaluate(saved["y"].astype(np.float64), saved["selected_fixation"], saved["subject"], saved["fixation"])
    expected = results["nested_selected"]["fixation"]["fixation_mae_per_subject"]
    return float(max(abs(a - b) for s in expected
                     for a, b in zip(scored["fixation_mae_per_subject"][s], expected[s])))


def warmup(reference: dict, candidate: dict, warmup_sec: float) -> dict:
    """
    Fixation MAE of the nested-selected predictions against the time since the recording's start
    (the window's end), both arms, per subject and averaged over subjects as compute_fixation_metrics
    does; and the same split at warmup_sec (the z-score's freeze time).
    """
    for key in ("y", "subject", "fixation"):
        if not np.array_equal(reference[key], candidate[key]):
            raise ValueError(f"the two runs' windows differ ({key})")
    y, subjects, fixation = candidate["y"].astype(np.float64), candidate["subject"], candidate["fixation"]
    end_sec = (candidate["window_start"] + window_samples(FS)) / FS

    def scored(mask):
        out = {}
        for arm, pred in (("reference", reference["selected_fixation"]), ("causal", candidate["selected_fixation"])):
            m = mask & np.isfinite(pred).all(axis=1)
            out[arm] = evaluate(y[m], pred[m], subjects[m], fixation[m])
        return out

    bins = []
    for lo, hi in zip(WARMUP_EDGES_SEC[:-1], WARMUP_EDGES_SEC[1:]):
        mask = (end_sec > lo) & (end_sec <= hi)
        if not (mask & fixation).any():
            continue
        s = scored(mask)
        ref, cand = s["reference"], s["causal"]
        bins.append({"from_sec": lo, "to_sec": None if np.isinf(hi) else hi,
                     "n_fixation_windows": cand["n_fixation_windows"],
                     "reference_deg": [round(ref["fixation_mae_h_deg"], 3), round(ref["fixation_mae_v_deg"], 3)],
                     "causal_deg": [round(cand["fixation_mae_h_deg"], 3), round(cand["fixation_mae_v_deg"], 3)],
                     "worse_by_deg": [round(cand["fixation_mae_h_deg"] - ref["fixation_mae_h_deg"], 3),
                                      round(cand["fixation_mae_v_deg"] - ref["fixation_mae_v_deg"], 3)]})
    split = {}
    for part, mask in (("before", end_sec <= warmup_sec), ("after", end_sec > warmup_sec)):
        s = scored(mask)
        c = compare(s["causal"]["fixation_mae_per_subject"], s["reference"]["fixation_mae_per_subject"],
                    f"causal, windows ending {part} {warmup_sec:g} s", f"current, windows ending {part} {warmup_sec:g} s")
        c["worse_by_deg"] = [float(x) for x in mean_change(s["causal"]["fixation_mae_per_subject"],
                                                           s["reference"]["fixation_mae_per_subject"])]
        c["share_of_fixation_windows"] = round(s["causal"]["n_fixation_windows"] / int(fixation.sum()), 4)
        c.pop("per_subject_deg")
        split[part] = c
    return {"bins": bins, f"split_at_{warmup_sec:g}s": split}


def group_delay() -> dict:
    """Group delay of the 30 Hz low-pass run once forward (the zero-phase filter has none) and of the notch."""
    pp = CFG.preprocessing
    b, a = sp_signal.butter(pp.filter_order, pp.lowpass_cutoff_hz / (FS / 2), btype="low")
    freqs = np.linspace(0.0, pp.lowpass_cutoff_hz, 301)
    _, gd = sp_signal.group_delay((b, a), w=freqs, fs=FS)
    ms = gd / FS * 1000.0
    step = sp_signal.lfilter(b, a, np.ones(int(FS)))
    bn, an = sp_signal.iirnotch(pp.notch_hz / (FS / 2), pp.notch_quality_factor)
    _, gdn = sp_signal.group_delay((bn, an), w=freqs, fs=FS)
    return {"filter": f"Butterworth order {pp.filter_order}, {pp.lowpass_cutoff_hz:g} Hz, fs {FS:g} Hz, one forward pass",
            "group_delay_ms": {"at_0hz": round(float(ms[0]), 2), "mean_0_to_10hz": round(float(ms[freqs <= 10].mean()), 2),
                               "at_10hz": round(float(np.interp(10.0, freqs, ms)), 2),
                               f"max_below_{pp.lowpass_cutoff_hz:g}hz": round(float(ms.max()), 2)},
            "step_response_50pct_ms": round(float(np.argmax(step >= 0.5)) / FS * 1000.0, 2),
            "zero_phase_group_delay_ms": 0.0,
            "notch_group_delay_ms_mean_0_to_10hz": round(float((gdn / FS * 1000.0)[freqs <= 10].mean()), 3),
            "note": "The window adds its own latency: a 300 ms window's estimate is available at its end."}


def validate(root: str) -> dict:
    normal, development, warm, fixed, checks = {}, {}, {}, {}, {}
    for dataset in CONFIRMATORY + DEVELOPMENT:
        ref, cand = _load(nested_path(root, dataset, REFERENCE)), _load(nested_path(root, dataset, CANDIDATE))
        if ref is None or cand is None:
            print(f"{dataset}: nested runs missing (reference {ref is not None}, candidate {cand is not None})")
            continue
        for name in CAUSAL_SWITCHES:
            if not cand.get(name) or ref.get(name, False):
                raise ValueError(f"{dataset}: {name} is {cand.get(name)} in the candidate, {ref.get(name)} in the reference")
        (normal if dataset in CONFIRMATORY else development)[dataset] = normal_comparison(ref, cand)
        fixed[dataset] = fixed_candidate_changes(ref, cand)
        ref_pred, cand_pred = (load_predictions(predictions_path(root, dataset, label)) for label in (REFERENCE, CANDIDATE))
        checks[dataset] = {"reference_predictions_reproduce_deg": check_predictions(ref_pred, ref),
                           "candidate_predictions_reproduce_deg": check_predictions(cand_pred, cand)}
        if max(checks[dataset].values()) > REPRODUCE_TOL_DEG:
            raise ValueError(f"{dataset}: saved predictions do not reproduce the results files: {checks[dataset]}")
        warm[dataset] = warmup(ref_pred, cand_pred, CFG.preprocessing.zscore_causal_sec)
    attribution = _load(os.path.join(root, "reports", "experiments", "causal", "attribution.json"))
    return {"plan": "docs/causal_plan.md", "margin_deg": MARGIN_DEG,
            "confirmatory": normal,
            "multiple_comparisons": family(normal),
            "decision": decide(normal),
            "development": development,
            "development_note": "Dataset 2 is development data (the pipeline was designed on it); never part of the decision.",
            "warmup": warm,
            "fixed_candidates": fixed,
            "group_delay": group_delay(),
            "exploratory_attribution": attribution,
            "prediction_checks": checks}


# --- before the run: the reference still reproduces ------------------------------------------

def _cache_fingerprint(cache_dir: str, prefix: str, fingerprint: str):
    """(file, stored fingerprint) of the cache load_cached_matrix would use for this fingerprint."""
    for path in (os.path.join(cache_dir, f"{prefix}_{fingerprint}.npz"), os.path.join(cache_dir, f"{prefix}.npz")):
        if os.path.isfile(path):
            with np.load(path) as f:
                return os.path.basename(path), (str(f["fingerprint"]) if "fingerprint" in f.files else None)
    return None, None


def _exactly_equal(rebuilt: dict, cached: dict) -> bool:
    return set(rebuilt) <= set(cached) and all(
        rebuilt[k].shape == cached[k].shape and
        (np.array_equal(rebuilt[k], cached[k], equal_nan=True) if rebuilt[k].dtype.kind == "f"
         else np.array_equal(rebuilt[k], cached[k])) for k in rebuilt)


def _preprocessing_description(trials) -> dict:
    """Notch decisions under both rules, and the past-only scale relative to the first-10% one."""
    from src.preprocessing.filtering import causal_notch, has_mains_spike, remove_baseline_drift, remove_noise
    from src.preprocessing.normalize import _signal_channel_names, running_stats

    channels = _signal_channel_names(trials)
    whole = past = total = 0
    ratios = {sec: [] for sec in SCALE_CHECK_SEC}
    for trial in trials:
        for ch in channels:
            x = remove_baseline_drift(np.asarray(trial.channels[ch], dtype=np.float64), trial.fs)
            zero_phase, forward = remove_noise(x, trial.fs, causal=False), remove_noise(x, trial.fs, causal=True)
            total += 1
            whole += bool(has_mains_spike(zero_phase, trial.fs))
            past += bool(not np.array_equal(causal_notch(forward, trial.fs), forward))
            first_10 = float(np.std(zero_phase[: max(1, len(zero_phase) // 10)]))
            _, std = running_stats(forward, trial.fs)
            for sec in SCALE_CHECK_SEC:
                ratios[sec].append(float(std[min(len(std) - 1, int(round(sec * trial.fs)) - 1)]) / first_10)
    return {"channel_recordings": total, "notch_applied_whole_recording_decision": whole,
            f"notch_applied_first_{CFG.preprocessing.notch_decision_sec:g}s_decision": past,
            "past_only_scale_over_first_10pct_scale": {
                f"at_{sec:g}s": {"median": round(float(np.median(r)), 3), "min": round(float(np.min(r)), 3),
                                 "max": round(float(np.max(r)), 3)} for sec, r in ratios.items()}}


def check_reference(root: str, datasets) -> dict:
    """
    With the switches at their defaults, under each reference run's own config: the fingerprint of
    every window's feature matrix must match the cache that run used, and the matrix of the window
    its folds selected, rebuilt with the current code, must equal that cache exactly.
    """
    from scripts.nested_cv import TRACKS, WINDOWS_SEC
    from src.config import load_config_from_yaml
    from src.features.regression_matrix import build_feature_matrix, load_cached_matrix, load_unified_trials, matrix_fingerprint

    defaults, report = _snapshot(), {}
    for dataset in datasets:
        _restore(defaults)
        results = _load(nested_path(root, dataset, REFERENCE))
        load_config_from_yaml(os.path.join(root, results["config"]))
        CFG.preprocessing.zscore_recentre = results["zscore_recentre"]
        assert not CFG.preprocessing.zscore_recentre and not any(getattr(CFG.preprocessing, s) for s in CAUSAL_SWITCHES)
        method, causal = TRACKS["realtime"]
        CFG.preprocessing.drift_removal_method, CFG.preprocessing.baseline_causal = method, causal
        cache_dir = os.path.join(root, "data", "processed_nested", dataset)
        trials = load_unified_trials()
        entry = {"config": results["config"], "fingerprints": {}}
        for w in WINDOWS_SEC:
            CFG.preprocessing.baseline_window_sec = w
            fingerprint = matrix_fingerprint(trials)
            path, stored = _cache_fingerprint(cache_dir, f"{REFERENCE}_{w:g}s", fingerprint)
            entry["fingerprints"][f"{w:g}s"] = {"current": fingerprint, "cache": path, "stored": stored,
                                                "match": stored == fingerprint}
        windows = Counter(parse_candidate(f["selected"]["fixation"])[0] for f in results["folds"])
        window = windows.most_common(1)[0][0]
        CFG.preprocessing.baseline_window_sec = window
        rebuilt = build_feature_matrix(trials)
        cached = load_cached_matrix(cache_dir, f"{REFERENCE}_{window:g}s", matrix_fingerprint(trials))
        entry["rebuild"] = {"window_sec": window,
                            "identical_to_cache": bool(cached is not None and _exactly_equal(rebuilt, cached)),
                            "max_abs_diff_from_cache": _max_difference(rebuilt, cached) if cached else float("inf")}
        del rebuilt, cached
        entry["preprocessing"] = _preprocessing_description(trials)
        entry["reproduces"] = bool(all(f["match"] for f in entry["fingerprints"].values())
                                   and entry["rebuild"]["identical_to_cache"])
        report[dataset] = entry
        print(f"{dataset}: {json.dumps(entry)}", flush=True)
    _restore(defaults)
    return report


# --- after the run: which step costs what (exploratory) --------------------------------------

def attribution(root: str, datasets) -> dict:
    """
    The reference run's most often selected candidate (inner fixation-MAE criterion; a tie goes to the
    earliest fold's), refit on the outer folds with only the low-pass or only the z-score made causal.
    The notch is not refit: reference_check.json shows that no recording's decision changes it.
    """
    from scripts.nested_cv import FEATURE_SETS, TRACKS, run_label
    from src.config import load_config_from_yaml
    from src.features.regression_matrix import cached_feature_matrix, load_unified_trials, stack_features
    from src.models.classical_ml import fit_predict_regression_fold
    from src.training.cv_splits import get_folds

    defaults, report = _snapshot(), {}
    for dataset in datasets:
        _restore(defaults)
        ref, cand = _load(nested_path(root, dataset, REFERENCE)), _load(nested_path(root, dataset, CANDIDATE))
        selected = [f["selected"]["fixation"] for f in ref["folds"]]
        counts = Counter(selected)
        name = max(counts, key=lambda n: (counts[n], -selected.index(n)))
        window, features, train = parse_candidate(name)
        load_config_from_yaml(os.path.join(root, ref["config"]))
        CFG.cv.xgb_device = ref["xgb_device"]
        CFG.preprocessing.zscore_recentre = False
        method, causal = TRACKS["realtime"]
        CFG.preprocessing.drift_removal_method, CFG.preprocessing.baseline_causal = method, causal
        CFG.preprocessing.baseline_window_sec = window
        cache_dir = os.path.join(root, "data", "processed_nested", dataset)
        trials = load_unified_trials()
        reference = ref["fixed_candidates"][name]["fixation_mae_per_subject"]
        entry = {"candidate": name, "selected_in_folds": counts[name], "arms": {}}
        arms = {"all_three (nested run)": cand["fixed_candidates"][name]["fixation_mae_per_subject"]}
        for arm, switch in (("lowpass_only", "lowpass_causal"), ("zscore_only", "zscore_causal")):
            setattr(CFG.preprocessing, switch, True)
            matrix = cached_feature_matrix(cache_dir, f"{run_label('realtime')}_{window:g}s", trials)
            X = stack_features(matrix, FEATURE_SETS[features])
            y, subjects, fixation = matrix["y"].astype(np.float64), matrix["subject"], matrix["fixation"]
            pred = np.full_like(y, np.nan)
            for tr, te in get_folds(subjects):
                p, _, kept = fit_predict_regression_fold(X, y, tr, te, "xgb", False, fixation, train)
                pred[kept] = p
            arms[arm] = evaluate(y, pred, subjects, fixation)["fixation_mae_per_subject"]
            setattr(CFG.preprocessing, switch, False)
            del matrix, X
        for arm, per_subject in arms.items():
            change = mean_change(per_subject, reference)
            entry["arms"][arm] = {"fixation_mae_deg": np.mean(list(per_subject.values()), axis=0).round(3).tolist(),
                                  "worse_by_deg": [round(float(x), 3) for x in change],
                                  "per_subject_deg": per_subject}
        entry["reference_fixation_mae_deg"] = np.mean(list(reference.values()), axis=0).round(3).tolist()
        report[dataset] = entry
        print(f"{dataset}: {name}: reference {entry['reference_fixation_mae_deg']}, " +
              ", ".join(f"{arm} worse by {a['worse_by_deg']}" for arm, a in entry["arms"].items()), flush=True)
    _restore(defaults)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check-reference", action="store_true")
    parser.add_argument("--attribution", action="store_true")
    parser.add_argument("--datasets", nargs="+", default=list(CONFIRMATORY + DEVELOPMENT))
    args = parser.parse_args()
    root = CFG.paths.project_root
    out_dir = os.path.join(root, "reports", "experiments", "causal")
    os.makedirs(out_dir, exist_ok=True)

    if args.check_reference or args.attribution:
        name = "reference_check.json" if args.check_reference else "attribution.json"
        report = (check_reference if args.check_reference else attribution)(root, args.datasets)
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        if args.check_reference:
            print(f"reference reproduces: {all(e['reproduces'] for e in report.values())}")
        print(f"Saved {path}")
        return

    results = validate(root)
    path = os.path.join(out_dir, "validation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    for group in ("confirmatory", "development"):
        for dataset, c in results[group].items():
            print(f"{dataset} ({group}): current {c['reference_mean_deg']} -> causal {c['model_mean_deg']}, "
                  f"worse by {[round(w, 3) for w in c['worse_by_deg']]} (CI of improvement H "
                  f"{c['improvement_ci95_deg']['h']}, V {c['improvement_ci95_deg']['v']}), improved "
                  f"{c['subjects_improved']}/{c['n_subjects']}, Wilcoxon p H {c['wilcoxon_p']['h']:.4f} "
                  f"V {c['wilcoxon_p']['v']:.4f}")
    for dataset, w in results["warmup"].items():
        print(f"{dataset} warm-up: " + "; ".join(
            f"{b['from_sec']:g}-{b['to_sec'] if b['to_sec'] is not None else 'end'} s {b['reference_deg']} -> "
            f"{b['causal_deg']}" for b in w["bins"]))
    print(f"group delay: {results['group_delay']['group_delay_ms']}")
    for name, crit in results["decision"]["criteria"].items():
        print(f"{name}: {'met' if crit['met'] else 'NOT met'} ({crit['rule']}; worse by {crit['worse_by_deg']})")
    print(f"decision: {results['decision']['outcome']}. Saved {path}")


if __name__ == "__main__":
    main()
