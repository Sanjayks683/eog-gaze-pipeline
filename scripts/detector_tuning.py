"""
scripts/detector_tuning.py
==========================
Fit the eye-movement detector's thresholds per subject instead of hand-setting them.

Summed saccade displacement drifts away over a 32 s segment: on Dataset 2 the vertical
error of the fitted estimator grows from about 3° in the first 8 s to about 17° in the
last 8 s. Missed blinks are not the cause (0.05% of blink windows on Dataset 2); missed
and spurious *movements* are, since a missed saccade leaves a step the sum never recovers
and a spurious one injects a displacement that was never made.

The detector's velocity thresholds were set by inspecting Dataset 2 and then reused
everywhere. The known-start protocol already fits the linear map on one part of a
subject's recording and tests on another, so the thresholds can be fitted the same way, at
no cost to the protocol: for each (fit, test) pair this searches the candidates below on
the fit part only, and scores the winner on the test part.

    python scripts/detector_tuning.py --dataset dataset2

Results: reports/experiments/detector_tuning/<dataset>/detector_tuning.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CFG, load_config_from_yaml  # noqa: E402
from src.evaluation.known_start import (_fit_estimators, _ms, detect_eye_movements,  # noqa: E402
                                        prepare_recording, segment_error, training_pairs)
from src.features.regression_matrix import load_unified_trials  # noqa: E402

# Onset must exceed offset, so pairs where it does not are skipped.
ONSETS = (6.0, 8.0, 10.0)
OFFSETS = (2.0, 4.0, 6.0)
MERGES = (100.0, 150.0, 250.0)
# The medians that measure each movement's start and end level: a longer window averages
# away more noise per event, which is what accumulates over a 32 s segment.
LEVEL_WINDOWS = (60.0, 100.0, 160.0, 240.0)
AFTER_GAPS = (30.0, 50.0, 100.0)


def apply_thresholds(d: dict, onset: float, offset: float, merge: float,
                     level_window: float = None, after_gap: float = None) -> None:
    """Re-detect movements on this recording with these settings (as prepare_recording does)."""
    cfg = CFG.known_start
    cfg.speed_onset_sd, cfg.speed_offset_sd, cfg.merge_ms = onset, offset, merge
    if level_window is not None:
        cfg.level_window_ms = level_window
    if after_gap is not None:
        cfg.after_gap_ms = after_gap
    d["level_win"] = _ms(cfg.level_window_ms, d["fs"])
    events = detect_eye_movements(d["hv"], d["fs"])
    keep = ~events["is_blink"]
    d["events"] = events
    d["mv_onset"] = events["onset"][keep]
    d["mv_before"] = events["before"][keep]
    d["mv_delta"] = events["delta"][keep]
    d["mv_known"] = events["offset"][keep] + _ms(cfg.after_gap_ms, d["fs"]) + d["level_win"]


def score(d: dict, segments: list, ones: np.ndarray) -> float:
    """Mean of the horizontal and vertical segment error over these long segments."""
    errors = [segment_error(d, seg, _fit_estimators(training_pairs(d, [w for s in segments for w in s], ones),
                                                    d)["saccades"], ones, "saccades")
              for seg in segments]
    return float(np.mean(errors)) if errors else float("inf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=["dataset1", "dataset2", "dataset3", "dataset4"])
    parser.add_argument("--sweep", default="thresholds", choices=["thresholds", "levels"],
                        help="velocity thresholds, or the level-measurement windows")
    args = parser.parse_args()

    root = CFG.paths.project_root
    load_config_from_yaml(os.path.join(root, "configs", f"{args.dataset}_known_start.yaml"))
    cfg = CFG.known_start
    defaults = (cfg.speed_onset_sd, cfg.speed_offset_sd, cfg.merge_ms, cfg.level_window_ms, cfg.after_gap_ms)
    if args.sweep == "thresholds":
        candidates = [c + defaults[3:] for c in itertools.product(ONSETS, OFFSETS, MERGES) if c[0] > c[1]]
    else:
        candidates = [defaults[:3] + c for c in itertools.product(LEVEL_WINDOWS, AFTER_GAPS)]
    ones = np.ones(2)

    trials = load_unified_trials()
    t0 = time.time()
    per_subject, baseline_errors, tuned_errors, chosen = {}, [], [], []
    for trial in trials:
        apply_thresholds_default = lambda d: apply_thresholds(d, *defaults)
        d = prepare_recording(trial)
        subject_base, subject_tuned, picks = [], [], []
        for fit_part, test_part in itertools.permutations(range(CFG.known_start.n_subsets), 2):
            fit_segments, test_segments = d["long"][fit_part], d["long"][test_part]
            if not fit_segments or not test_segments:
                continue
            apply_thresholds_default(d)
            subject_base.append(score(d, test_segments, ones))

            best, best_score = defaults, float("inf")
            for candidate in candidates:
                apply_thresholds(d, *candidate)
                s = score(d, fit_segments, ones)
                if s < best_score:
                    best, best_score = candidate, s
            apply_thresholds(d, *best)
            subject_tuned.append(score(d, test_segments, ones))
            picks.append(best)

        per_subject[trial.subject_id] = {
            "baseline_mean_deg": round(float(np.mean(subject_base)), 3),
            "tuned_mean_deg": round(float(np.mean(subject_tuned)), 3),
            "chosen": [list(p) for p in picks],
        }
        baseline_errors += subject_base
        tuned_errors += subject_tuned
        chosen += picks
        print(f"{trial.subject_id}: baseline {np.mean(subject_base):.2f} -> tuned "
              f"{np.mean(subject_tuned):.2f} deg ({time.time() - t0:.0f}s)", flush=True)

    (cfg.speed_onset_sd, cfg.speed_offset_sd, cfg.merge_ms,
     cfg.level_window_ms, cfg.after_gap_ms) = defaults  # leave CFG as it was
    counts = {str(list(c)): chosen.count(c) for c in set(chosen)}
    results = {
        "description": "per-subject eye-movement detector thresholds, fitted on one part of the "
                       "recording and scored on another (long 32 s segments, detected-saccade estimator)",
        "dataset": args.dataset, "sweep": args.sweep, "defaults": list(defaults),
        "candidates": len(candidates),
        "baseline_mean_deg": round(float(np.mean(baseline_errors)), 3),
        "tuned_mean_deg": round(float(np.mean(tuned_errors)), 3),
        "subjects_improved": int(sum(v["tuned_mean_deg"] < v["baseline_mean_deg"] for v in per_subject.values())),
        "n_subjects": len(per_subject),
        "chosen_counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "per_subject": per_subject,
    }
    out_dir = os.path.join(root, "reports", "experiments", "detector_tuning", args.dataset)
    name = f"detector_tuning_{args.sweep}.json"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n{args.dataset}: {results['baseline_mean_deg']:.2f} -> {results['tuned_mean_deg']:.2f} deg, "
          f"{results['subjects_improved']}/{results['n_subjects']} subjects improved")
    print("most chosen:", list(results["chosen_counts"])[:3])
    print(f"Saved {os.path.join(out_dir, name)}")


if __name__ == "__main__":
    main()
