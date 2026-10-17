"""
scripts/gaze_aware_drift.py
===========================
Development of the gaze-aware drift baseline (src/preprocessing/gaze_aware.py) on Dataset 2.

A past-only rolling baseline absorbs any gaze offset that lasts as long as its window, so when
gaze stays on one side the model sees centred gaze (scripts/range_stress_test.py). Here the
baseline is fitted to each channel minus its gaze contribution instead. This script compares
the standard and the gaze-aware baseline under the stress-test protocol: XGBoost (context + range
features, weighted training) trained on the other subjects' full recordings and scored on the
test subject's full recording and on recordings rebuilt so that gaze stays to the right or at
the top.

  --gaze oracle   the gaze contribution comes from the true gaze: an upper bound, to find out
                  whether the idea can work at all before building the real version
  --gaze model    the contribution comes from the model's own estimate: a first, standard pass
                  (context + range features), out-of-fold for every subject — inner folds for the
                  training subjects, so no test subject reaches the training data — then a second
                  pass on gaze-aware features. The transition gate is on.
  --gains whole   (default) one gain and delay per channel from the whole recording: not causal
  --gains causal  gain and delay refitted per block from past changes only, contribution off for
                  the first 60 s (src/preprocessing/gaze_aware.py, gaze_contribution)
  --gaze none     a control: the standard baseline, passed through the same hook, so the only
                  change is that the z-score keeps the cleaned signal's zero instead of
                  re-centring on the first 10% of the recording (src/preprocessing/normalize.py)

Everything here is exploratory development; a frozen method would be validated separately.

    python scripts/gaze_aware_drift.py --gaze oracle

Results: reports/experiments/gaze_aware/dataset2/gaze_aware_<gaze>.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.nested_cv import evaluate  # noqa: E402
from scripts.range_stress_test import keep_mask, splice, trial_cues  # noqa: E402
from src.config import CFG, load_config_from_yaml  # noqa: E402
from src.features.regression_matrix import (build_feature_matrix, load_matrix, load_unified_trials,  # noqa: E402
                                            matrix_fingerprint, save_matrix, stack_features)
from src.models.classical_ml import fit_predict_regression_fold  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from src.config import window_samples  # noqa: E402
from src.preprocessing.filtering import remove_baseline_drift  # noqa: E402
from src.preprocessing.gaze_aware import (GAZE_AWARE_VERSION, gaze_aware_baseline, gaze_contribution,  # noqa: E402
                                          transition_gate)
from src.training.cv_splits import get_folds  # noqa: E402

# The range features locate the screen centre from the spread of recent gaze, and the context
# features compare the main baseline with others that still absorb lasting offsets: both assume
# gaze covers the screen. Engineered features alone make no such assumption.
FEATURE_SETS = {"engineered": ["engineered"], "context": ["engineered", "context"],
                "range": ["engineered", "context", "range"]}
SCENARIOS = ("full", "right", "top")
CAUSAL_GAINS = False  # set from --gains in main()


def signal_channels(trial) -> list:
    return [c for c in trial.channels if c in ("H", "V") or c.startswith("EOG_")]


def with_oracle_baseline(trial):
    """A copy whose channels get a gaze-aware baseline built from the true gaze."""
    out = copy.deepcopy(trial)
    gaze = np.asarray(trial.target_angle, dtype=np.float64)
    pp = CFG.preprocessing
    drift_free = {}
    for ch in signal_channels(trial):
        x = np.asarray(trial.channels[ch], dtype=np.float64)
        contribution, _ = gaze_contribution(x, gaze, trial.fs, causal=CAUSAL_GAINS)
        drift_free[ch] = x - gaze_aware_baseline(x, contribution, trial.fs, window_sec=pp.baseline_window_sec,
                                                 clip_mad=pp.baseline_clip_mad)
    out.metadata["drift_free"] = drift_free
    return out


def with_null_baseline(trial):
    """A copy whose channels get the configured baseline through the drift-free hook (control)."""
    out = copy.deepcopy(trial)
    out.metadata["drift_free"] = {ch: remove_baseline_drift(np.asarray(trial.channels[ch], dtype=np.float64), trial.fs)
                                  for ch in signal_channels(trial)}
    return out


def with_estimated_baseline(trial, estimate: np.ndarray, gate_on: bool = True):
    """A copy whose channels get a gaze-aware baseline built from a per-sample gaze estimate."""
    out = copy.deepcopy(trial)
    pp = CFG.preprocessing
    drift_free = {}
    for ch in signal_channels(trial):
        x = np.asarray(trial.channels[ch], dtype=np.float64)
        contribution, g = gaze_contribution(x, estimate, trial.fs, causal=CAUSAL_GAINS)
        # the gate follows the delayed estimate, which is the one aligned with the signal
        gate = transition_gate(g, trial.fs) if gate_on else np.isfinite(g).all(axis=1)
        drift_free[ch] = x - gaze_aware_baseline(x, contribution, trial.fs, window_sec=pp.baseline_window_sec,
                                                 clip_mad=pp.baseline_clip_mad, gate=gate)
    out.metadata["drift_free"] = drift_free
    return out


def per_sample(trial, matrix: dict, pred: np.ndarray) -> np.ndarray:
    """(n_samples, 2) the latest window prediction whose window has ended (causal), NaN before."""
    rows = np.flatnonzero(matrix["subject"] == trial.subject_id)
    ends = matrix["window_start"][rows] + window_samples(trial.fs)
    order = np.argsort(ends, kind="stable")
    ends, p = ends[order], pred[rows][order]
    j = np.searchsorted(ends, np.arange(len(trial.channels["H"])), side="right") - 1
    out = np.full((len(j), 2), np.nan)
    out[j >= 0] = p[j[j >= 0]]
    return out


def fit_predict(X_train, y_train, fix_train, X_test):
    """Train the configured XGBoost on the given rows and predict the test rows."""
    X = np.vstack([X_train, X_test])
    y = np.vstack([y_train, np.zeros((len(X_test), 2))])
    fix = np.r_[fix_train, np.zeros(len(X_test), bool)]
    train_idx, test_idx = np.arange(len(X_train)), np.arange(len(X_train), len(X))
    pred, _, kept = fit_predict_regression_fold(X, y, train_idx, test_idx, "xgb", False, fix,
                                                CFG.cv.regression_train_windows)
    out = np.full((len(X_test), 2), np.nan)
    out[kept - len(X_train)] = pred
    return out


def run_model_mode(trials, standard: dict) -> dict:
    """Two passes per outer fold: standard estimate, then gaze-aware features from that estimate."""
    full = standard["full"]
    first_blocks = FEATURE_SETS["range"]
    by_subject = {t.subject_id: t for t in trials}
    scenario_trial = {sc: {t.subject_id: t for t in scenario_trials(trials, sc)} for sc in SCENARIOS}
    preds = {(fs_name, sc): np.full_like(standard[sc]["y"], np.nan, dtype=np.float64)
             for fs_name in FEATURE_SETS for sc in SCENARIOS}
    t0 = time.time()
    for k, (tr, te) in enumerate(get_folds(full["subject"])):
        train_subjects = sorted(set(full["subject"][tr].tolist()))
        test_subjects = sorted(set(full["subject"][te].tolist()))
        X1 = stack_features(full, first_blocks)
        y = full["y"].astype(np.float64)

        # first pass for the training subjects: inner folds over the training subjects only
        first_train = np.full_like(y, np.nan)
        groups = full["subject"][tr]
        for itr, ite in GroupKFold(4).split(tr, groups=groups):
            first_train[tr[ite]] = fit_predict(X1[tr[itr]], y[tr[itr]], full["fixation"][tr[itr]], X1[tr[ite]])
        # first pass for the test subjects: all training subjects
        first_test = {sc: fit_predict(X1[tr], y[tr], full["fixation"][tr], stack_features(standard[sc], first_blocks)
                                      [np.isin(standard[sc]["subject"], test_subjects)]) for sc in SCENARIOS}

        # gaze-aware recordings
        train_recs = [with_estimated_baseline(by_subject[s], per_sample(by_subject[s], full, first_train))
                      for s in train_subjects]
        train_matrix = build_feature_matrix(train_recs)
        for sc in SCENARIOS:
            rows = np.flatnonzero(np.isin(standard[sc]["subject"], test_subjects))
            est = np.full_like(standard[sc]["y"], np.nan, dtype=np.float64)
            est[rows] = first_test[sc]
            test_recs = [with_estimated_baseline(scenario_trial[sc][s], per_sample(scenario_trial[sc][s], standard[sc], est))
                         for s in test_subjects]
            test_matrix = build_feature_matrix(test_recs)
            # same window order as the standard matrix for these subjects
            assert np.array_equal(test_matrix["window_start"], standard[sc]["window_start"][rows])
            for fs_name, blocks in FEATURE_SETS.items():
                preds[(fs_name, sc)][rows] = fit_predict(stack_features(train_matrix, blocks),
                                                         train_matrix["y"].astype(np.float64),
                                                         train_matrix["fixation"], stack_features(test_matrix, blocks))
        print(f"fold {k}: test {test_subjects} ({time.time() - t0:.0f}s)", flush=True)
    return preds


def scenario_trials(trials, scenario):
    if scenario == "full":
        return trials
    out = []
    for t in trials:
        cues = trial_cues(t)
        out.append(splice(t, cues, keep_mask(cues, scenario, np.random.RandomState(0), {})))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gaze", default="oracle", choices=["oracle", "model", "none"])
    parser.add_argument("--gains", default="whole", choices=["whole", "causal"])
    parser.add_argument("--xgb-device", default="cuda")
    args = parser.parse_args()
    global CAUSAL_GAINS
    CAUSAL_GAINS = args.gains == "causal"
    tag = f"v{GAZE_AWARE_VERSION}_{args.gaze}" + ("_causal" if CAUSAL_GAINS and args.gaze != "none" else "")

    root = CFG.paths.project_root
    load_config_from_yaml(os.path.join(root, "configs", "dataset2_range_causal_weighted.yaml"))
    CFG.cv.xgb_device = args.xgb_device
    trials = load_unified_trials()

    t0 = time.time()
    matrices = {}
    cache_dir = os.path.join(root, "data", "processed_gaze_aware", "dataset2")
    for baseline in (("standard",) if args.gaze == "model" else ("standard", "gaze_aware")):
        for scenario in SCENARIOS:
            source = scenario_trials(trials, scenario)
            # the fingerprint covers the trials; the baseline kind is part of the file name
            name = (f"standard_{scenario}" if baseline == "standard"
                    else f"gaze_aware_{tag}_{scenario}")
            path = os.path.join(cache_dir, f"{name}.npz")
            fingerprint = matrix_fingerprint(source)
            cached = load_matrix(path, fingerprint)
            if cached is None:
                make = with_oracle_baseline if args.gaze == "oracle" else with_null_baseline
                built = [make(t) for t in source] if baseline == "gaze_aware" else source
                cached = build_feature_matrix(built)
                save_matrix(path, cached, fingerprint)
                print(f"built {baseline} {scenario} ({time.time() - t0:.0f}s)", flush=True)
            matrices[(baseline, scenario)] = cached

    model_preds = None
    if args.gaze == "model":
        model_preds = run_model_mode(trials, {sc: matrices[("standard", sc)] for sc in SCENARIOS})

    results = {"description": "standard vs gaze-aware drift baseline, stress-test protocol, Dataset 2",
               "gaze": args.gaze, "gains": args.gains, "gaze_aware_version": GAZE_AWARE_VERSION, "exploratory": True,
               "scenarios": {}}
    for scenario in SCENARIOS:
      for feature_set, blocks in FEATURE_SETS.items():
        entry = {}
        for baseline in ("standard", "gaze_aware"):
            if baseline == "gaze_aware" and model_preds is not None:
                test = matrices[("standard", scenario)]
                entry[baseline] = evaluate(test["y"].astype(np.float64), model_preds[(feature_set, scenario)],
                                           test["subject"], test["fixation"])
                continue
            full, test = matrices[(baseline, "full")], matrices[(baseline, scenario)]
            X_all = np.vstack([stack_features(full, blocks), stack_features(test, blocks)])
            y_all = np.vstack([full["y"], test["y"]]).astype(np.float64)
            fix_all = np.r_[full["fixation"], test["fixation"]]
            pred = np.full_like(test["y"], np.nan, dtype=np.float64)
            offset = len(full["y"])
            for tr, te in get_folds(full["subject"]):
                test_rows = np.flatnonzero(np.isin(test["subject"], list(set(full["subject"][te].tolist()))))
                p, _, kept = fit_predict_regression_fold(X_all, y_all, tr, offset + test_rows, "xgb", False,
                                                         fix_all, CFG.cv.regression_train_windows)
                pred[kept - offset] = p
            entry[baseline] = evaluate(test["y"].astype(np.float64), pred, test["subject"], test["fixation"])
        s, g = entry["standard"], entry["gaze_aware"]
        print(f"{scenario:6s} {feature_set:10s} standard {s['fixation_mae_h_deg']:.2f} / {s['fixation_mae_v_deg']:.2f} | "
              f"gaze-aware ({args.gaze}) {g['fixation_mae_h_deg']:.2f} / {g['fixation_mae_v_deg']:.2f}", flush=True)
        results["scenarios"].setdefault(scenario, {})[feature_set] = entry

    out_dir = os.path.join(root, "reports", "experiments", "gaze_aware", "dataset2")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"gaze_aware_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
