"""
tests/test_robustness_scripts.py
================================
Pieces of the nested cross-validation, range stress test and statistics scripts
that can be checked without the datasets.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.nested_cv import evaluate, run_nested
from scripts.range_stress_test import anchor_predictions, keep_mask, splice, trial_cues
from scripts.subject_statistics import compare, correct_primary_family, holm
from src.data.schema import Trial

FS = 256.0


def _cued_trial(n_trials: int, seed: int = 0, lead_in: int = 100) -> Trial:
    """Dataset-2-like recording: a lead-in, then cue P1 for 1 s, P2 for 1 s, blink interval 2 s."""
    rng = np.random.RandomState(seed)
    sec = int(FS)
    cs, target = [0] * lead_in, [np.zeros(2)] * lead_in
    for _ in range(n_trials):
        p1, p2 = rng.uniform(-20, 20, 2), rng.uniform(-20, 20, 2)
        cs += [1] * sec + [2] * sec + [3] * 2 * sec
        target += [p1] * sec + [p2] * 3 * sec
    target = np.array(target)
    channels = {"H": target[:, 0].copy(), "V": target[:, 1].copy(), "ControlSignal": np.array(cs)}
    return Trial(subject_id="S1", trial_id="S1_trial", dataset_source="dataset2", montage_type="monopolar",
                 fs=FS, channels=channels, target_angle=target)


def test_stress_test_splices_the_lead_in_and_the_selected_trials_only():
    trial = _cued_trial(n_trials=60)
    cues = trial_cues(trial)
    assert len(cues) == 60 and cues[0][0] == 100

    counts = {}
    right = keep_mask(cues, "right", np.random.RandomState(0), counts)
    counts["right"] = int(right.sum())
    random = keep_mask(cues, "random_right", np.random.RandomState(0), counts)
    assert 0 < counts["right"] < 60 and random.sum() == counts["right"]
    block = keep_mask(cues, "block_right", np.random.RandomState(0), counts)
    assert block.sum() == counts["right"] and np.all(np.diff(np.flatnonzero(block)) == 1)

    spliced = splice(trial, cues, right)
    n = 100 + 4 * int(FS) * counts["right"]
    assert len(spliced.channels["H"]) == len(spliced.target_angle) == n
    assert (spliced.target_angle[100:, 0] > 0).all()
    assert len(trial.channels["H"]) == 100 + 60 * 4 * int(FS)  # the original is untouched


def test_stress_test_splices_head_pose_along_its_sample_axis():
    """Head pose is stored as (axes, samples), so splicing must cut columns, not rows."""
    trial = _cued_trial(n_trials=20)
    n = len(trial.channels["H"])
    trial.head_pose = np.vstack([np.arange(n), np.arange(n) * 2.0, np.arange(n) * 3.0])
    cues = trial_cues(trial)
    mask = keep_mask(cues, "right", np.random.RandomState(0), {})

    spliced = splice(trial, cues, mask)

    assert spliced.head_pose.shape == (3, len(spliced.channels["H"]))
    # the kept columns are the kept sample indices, in order
    assert np.array_equal(spliced.head_pose[1], spliced.head_pose[0] * 2.0)
    assert trial.head_pose.shape == (3, n)  # the original is untouched


def test_nested_evaluate_scores_only_windows_with_a_prediction():
    y = np.zeros((4, 2))
    pred = np.array([[1.0, 1.0], [np.nan, np.nan], [3.0, 3.0], [1.0, 1.0]])
    out = evaluate(y, pred, np.array(["A", "A", "B", "B"]), np.array([True, True, True, False]))

    assert out["fixation_mae_h_deg"] == pytest.approx(2.0)
    assert out["rmse_h_deg"] == pytest.approx(np.sqrt(11 / 3))
    assert out["score_fixation"] == pytest.approx(2.0)


def test_statistics_compare_pairs_subjects():
    reference = {f"S{i}": [2.0 + i, 3.0 + i] for i in range(10)}
    model = {s: [h - (0.5 + 0.1 * i), v + 0.2] for i, (s, (h, v)) in enumerate(reference.items())}
    out = compare(model, reference, "model", "reference")

    assert out["improvement_deg"] == pytest.approx([0.95, -0.2])
    lo, hi = out["improvement_ci95_deg"]["h"]
    assert 0.5 <= lo < 0.95 < hi <= 1.4
    assert out["subjects_improved"] == {"h": 10, "v": 0}
    assert out["wilcoxon_p"]["h"] < 0.01


def test_feature_cache_is_reused_only_for_the_fingerprint_it_was_written_with(tmp_path):
    from src.features.regression_matrix import load_matrix, save_matrix

    path = str(tmp_path / "matrix.npz")
    save_matrix(path, {"engineered": np.ones((2, 3))}, "abc")

    assert sorted(load_matrix(path, "abc")) == ["engineered"]  # the fingerprint is not a feature block
    assert load_matrix(path, "other") is None                   # caller rebuilds
    assert load_matrix(str(tmp_path / "missing.npz"), "abc") is None


def test_head_pose_candidates_are_dropped_when_the_matrix_has_no_head_block():
    from scripts.nested_cv import select_feature_sets

    with_head = select_feature_sets({"head": np.zeros((4, 3))})
    empty_head = select_feature_sets({"head": np.zeros((4, 0))})
    no_key = select_feature_sets({"engineered": np.zeros((4, 2))})  # cache written before the block existed

    assert "range+head" in with_head
    assert "range+head" not in empty_head and len(empty_head) == 3
    assert empty_head == no_key  # a missing key must behave like no head-pose columns, not raise


def test_fingerprint_covers_every_channel_the_targets_and_the_head_pose():
    import copy

    from src.data.schema import Trial
    from src.features.regression_matrix import matrix_fingerprint

    rng = np.random.RandomState(0)
    n = 4000
    trial = Trial(subject_id="S1", trial_id="S1_trial", dataset_source="dataset3", montage_type="monopolar",
                  fs=256.0, channels={"H": rng.randn(n), "V": rng.randn(n), "EOG_0": rng.randn(n),
                                      "ControlSignal": np.tile([1, 2, 3], n)[:n].astype(float)},
                  target_angle=rng.randn(n, 2), head_pose=rng.randn(n, 3))
    base = matrix_fingerprint([trial])

    assert matrix_fingerprint([copy.deepcopy(trial)]) == base  # same data, same fingerprint
    for change in ("H", "EOG_0", "ControlSignal"):
        other = copy.deepcopy(trial)
        other.channels[change][:100] += 5.0
        assert matrix_fingerprint([other]) != base, change
    other = copy.deepcopy(trial)
    other.target_angle[:100] += 1.0
    assert matrix_fingerprint([other]) != base, "target_angle"
    other = copy.deepcopy(trial)
    other.head_pose[:100] += 1.0
    assert matrix_fingerprint([other]) != base, "head_pose"


def test_a_cache_without_a_fingerprint_is_used_but_warns(tmp_path):
    from src.features.regression_matrix import load_matrix

    path = str(tmp_path / "legacy.npz")
    np.savez(path, engineered=np.zeros((2, 2)))

    with pytest.warns(UserWarning, match="predates cache fingerprinting"):
        assert load_matrix(path, "abc") is not None


def test_holm_scales_each_p_value_by_its_rank_and_stays_monotone():
    out = holm({"a": 0.01, "b": 0.02, "c": 0.5})

    assert out["a"] == pytest.approx(0.03)   # 3 x 0.01
    assert out["b"] == pytest.approx(0.04)   # 2 x 0.02
    assert out["c"] == pytest.approx(0.5)
    assert holm({"a": 0.4, "b": 0.5})["b"] == pytest.approx(0.8)  # never drops below an earlier one
    assert holm({"a": 0.9, "b": 0.95})["b"] == 1.0                # capped at 1


def test_primary_family_correction_only_touches_the_primary_comparisons():
    results = {
        "dataset1": {"realtime": {"wilcoxon_p": {"h": 0.03, "v": 0.03}},
                     "offline": {"wilcoxon_p": {"h": 0.03, "v": 0.03}}},
        "dataset2": {"realtime": {"wilcoxon_p": {"h": 0.01, "v": 0.002}},
                     "offline": {"wilcoxon_p": {"h": 0.004, "v": 0.19}}},
    }
    family = correct_primary_family(results)

    assert family["n_tests"] == 4  # two datasets x two axes; datasets 3 and 4 are absent here
    assert results["dataset1"]["realtime"]["wilcoxon_p_holm"]["h"] == pytest.approx(0.06)  # 2 x 0.03
    assert results["dataset2"]["realtime"]["wilcoxon_p_holm"]["v"] == pytest.approx(0.008)
    # the offline tracks are secondary: raw p-values only
    assert "wilcoxon_p_holm" not in results["dataset1"]["offline"]
    assert "wilcoxon_p_holm" not in results["dataset2"]["offline"]


def test_anchored_estimates_remove_a_constant_offset_after_each_anchor():
    n = 40
    window_start = np.arange(n) * 10
    y = np.column_stack([np.arange(n, dtype=float), np.zeros(n)])
    fixation = np.ones(n, dtype=bool)
    fixation[0] = False
    out = anchor_predictions(y, y + 5.0, np.array(["A"] * n), fixation, window_start, interval=100)

    anchors = [1, 10, 20, 30]  # first fixation window at or after samples 0, 100, 200, 300
    assert np.isnan(out[anchors]).all() and np.isnan(out[0]).all()
    scored = np.isfinite(out).all(axis=1)
    assert scored.sum() == n - 5 and np.allclose(out[scored], y[scored])


def test_run_nested_picks_the_candidate_that_wins_on_inner_folds():
    rng = np.random.RandomState(0)
    subjects = np.repeat([f"S{i}" for i in range(10)], 20)
    y = rng.randn(200, 2)
    fixation = np.ones(200, dtype=bool)

    def fit_predict(error, train_idx, test_idx, out):
        out[test_idx] = y[test_idx] + error

    selected, fixed, folds, _ = run_nested([0.5, 0.1, 1.0], fit_predict, y, subjects, fixation, name=str)
    assert all(fold["selected"] == {"fixation": "0.1", "rmse": "0.1"} for fold in folds)
    assert np.allclose(selected["fixation"], y + 0.1)
    assert np.allclose(fixed[1.0], y + 1.0)


def _nested(per_subject: dict) -> dict:
    """A minimal nested_cv_results.json with the given nested-selected per-subject fixation MAE."""
    mean = np.mean(list(per_subject.values()), axis=0)
    row = {"fixation_mae_per_subject": per_subject, "fixation_mae_h_deg": mean[0], "fixation_mae_v_deg": mean[1],
           "rmse_h_deg": mean[0], "rmse_v_deg": mean[1]}
    return {"nested_selected": {"fixation": row, "rmse": row},
            "folds": [{"selected": {"fixation": "window=30s features=range train=fixation"}}]}


def _stress(per_scenario: dict) -> dict:
    return {"scenarios": {sc: {"range": {"fixation_mae_per_subject": ps}, "context": {"fixation_mae_per_subject": ps}}
                          for sc, ps in per_scenario.items()}}


def test_the_recentring_rule_needs_no_harm_everywhere_and_a_stress_gain_beyond_the_margin():
    from scripts.recentring_validation import decide, normal_comparison, stress_comparison

    rng = np.random.RandomState(0)
    subjects = [f"S{i}" for i in range(1, 9)]
    ref = {s: [2.0 + rng.rand(), 2.0 + rng.rand()] for s in subjects}
    shifted = lambda d, dh, dv: {s: [v[0] + dh, v[1] + dv] for s, v in d.items()}
    # The candidate's changes differ a little between subjects (±0.01, mean 0), as real ones do: a
    # comparison whose differences are all zero leaves scipy's Wilcoxon test dividing by zero.
    jitter = {s: 0.01 * (-1) ** i for i, s in enumerate(subjects)}
    moved = lambda d, dh, dv: {s: [v[0] + dh + jitter[s], v[1] + dv + jitter[s]] for s, v in d.items()}
    normal = {d: normal_comparison(_nested(ref), _nested(moved(ref, 0.05, -0.2)))
              for d in ("dataset1", "dataset3", "dataset4")}
    assert np.allclose(normal["dataset1"]["worse_by_deg"], [0.05, -0.2])
    stress_ref = _stress({"full": ref, "right": shifted(ref, 5, 0), "top": shifted(ref, 0, 5)})
    good = {"dataset3": stress_comparison(stress_ref, _stress({"full": moved(ref, 0, 0), "right": moved(ref, 3, 0.1),
                                                                "top": moved(ref, -0.1, 2)}))}
    assert np.isclose(good["dataset3"]["right"]["range"]["improvement_mean_hv_deg"], (2 - 0.1) / 2)
    assert decide(normal, good)["adopt"]

    # 0.11 deg worse on one axis of one dataset is beyond the margin
    harmed = dict(normal, dataset4=normal_comparison(_nested(ref), _nested(moved(ref, 0.11, -1.0))))
    result = decide(harmed, good)
    assert not result["adopt"] and not result["criteria"]["no_harm_dataset4"]["met"]
    # a stress gain no larger than the margin is not an improvement
    small = {"dataset3": stress_comparison(stress_ref, _stress({"full": moved(ref, 0, 0), "right": moved(ref, 4.9, 0.0),
                                                                 "top": moved(ref, 0, 3)}))}
    result = decide(normal, small)
    assert not result["adopt"] and not result["criteria"]["stress_dataset3_right"]["met"]
    with pytest.raises(ValueError, match="dataset3"):
        decide({k: v for k, v in normal.items() if k != "dataset3"}, good)


def test_two_settings_caching_the_same_dataset_and_window_keep_separate_files(tmp_path, monkeypatch):
    """
    realtime_60s under the nested config and under the known-start config used to share one file,
    each run overwriting the other's. Now each fingerprint has its own file, and a cache written
    under the old un-keyed name is still used when its fingerprint matches.
    """
    from src.config import CFG
    from src.features.regression_matrix import (cached_feature_matrix, keyed_cache_path, load_matrix,
                                                matrix_fingerprint, save_matrix)

    trial = _cued_trial(n_trials=4)
    cache_dir = str(tmp_path)

    def builder(value):
        def build(trials):
            return {"engineered": np.full((3, 2), value, dtype=np.float32)}
        return build

    def never(trials):
        raise AssertionError("rebuilt a matrix that was cached")

    monkeypatch.setattr(CFG.preprocessing, "context_head_pose", False)
    fp_a = matrix_fingerprint([trial])
    a = cached_feature_matrix(cache_dir, "realtime_60s", [trial], build=builder(1.0))
    monkeypatch.setattr(CFG.preprocessing, "context_head_pose", True)  # another config, same name
    fp_b = matrix_fingerprint([trial])
    b = cached_feature_matrix(cache_dir, "realtime_60s", [trial], build=builder(2.0))
    assert fp_a != fp_b and a["engineered"][0, 0] == 1.0 and b["engineered"][0, 0] == 2.0

    monkeypatch.setattr(CFG.preprocessing, "context_head_pose", False)  # back to the first config
    again = cached_feature_matrix(cache_dir, "realtime_60s", [trial], build=never)
    assert again["engineered"][0, 0] == 1.0
    assert load_matrix(keyed_cache_path(cache_dir, "realtime_60s", fp_a), fp_a)["engineered"][0, 0] == 1.0
    assert load_matrix(keyed_cache_path(cache_dir, "realtime_60s", fp_b), fp_b)["engineered"][0, 0] == 2.0

    # A cache under the old, un-keyed name is reused when its fingerprint matches ...
    save_matrix(str(tmp_path / "offline_30s.npz"), builder(5.0)([trial]), fp_a)
    assert cached_feature_matrix(cache_dir, "offline_30s", [trial], build=never)["engineered"][0, 0] == 5.0
    # ... and left untouched when another config needs the name: that one gets its own file.
    monkeypatch.setattr(CFG.preprocessing, "context_head_pose", True)
    assert cached_feature_matrix(cache_dir, "offline_30s", [trial], build=builder(6.0))["engineered"][0, 0] == 6.0
    assert load_matrix(str(tmp_path / "offline_30s.npz"), fp_a)["engineered"][0, 0] == 5.0


def _nested_fixed(per_subject: dict, fixed: dict = None) -> dict:
    out = _nested(per_subject)
    out["fixed_candidates"] = fixed or {}
    return out


def test_the_causal_rule_allows_at_most_the_margin_on_every_confirmatory_axis():
    from scripts.causal_validation import decide, normal_comparison

    rng = np.random.RandomState(0)
    subjects = [f"S{i}" for i in range(1, 9)]
    ref = {s: [2.0 + rng.rand(), 2.0 + rng.rand()] for s in subjects}
    jitter = {s: 0.01 * (-1) ** i for i, s in enumerate(subjects)}
    moved = lambda d, dh, dv: {s: [v[0] + dh + jitter[s], v[1] + dv + jitter[s]] for s, v in d.items()}
    normal = {d: normal_comparison(_nested(ref), _nested(moved(ref, 0.10, 0.03))) for d in ("dataset1", "dataset3", "dataset4")}
    assert np.allclose(normal["dataset1"]["worse_by_deg"], [0.10, 0.03])
    assert decide(normal)["adopt"]  # exactly the margin is allowed
    # Dataset 2 (development) is never part of the decision, however much worse
    assert decide(dict(normal, dataset2=normal_comparison(_nested(ref), _nested(moved(ref, 2.0, 2.0)))))["adopt"]
    worse = dict(normal, dataset3=normal_comparison(_nested(ref), _nested(moved(ref, -0.5, 0.11))))
    result = decide(worse)
    assert not result["adopt"] and not result["criteria"]["no_more_than_margin_worse_dataset3"]["met"]
    assert result["outcome"].startswith("keep both")
    with pytest.raises(ValueError, match="dataset4"):
        decide({k: v for k, v in normal.items() if k != "dataset4"})


def test_the_warm_up_analysis_bins_windows_by_time_since_the_recording_start():
    from scripts.causal_validation import warmup
    from src.config import window_samples

    win = window_samples(FS)
    starts = np.arange(0, int(300 * FS), int(0.15 * FS))
    n = len(starts)
    subjects = np.array(["S1", "S2"] * (n // 2) + ["S1"] * (n % 2))
    fixation = np.ones(n, dtype=bool)
    y = np.zeros((n, 2))
    end = (starts + win) / FS
    early = end <= 100.0
    ref = {"y": y, "subject": subjects, "fixation": fixation, "selected_fixation": np.full((n, 2), 1.0)}
    causal = dict(ref, window_start=starts, selected_fixation=np.where(early[:, None], 3.0, 1.2) * np.ones((n, 2)))
    out = warmup(ref, causal, 100.0)
    first = out["bins"][0]
    assert first["from_sec"] == 0.0 and first["to_sec"] == 10.0
    assert first["reference_deg"] == [1.0, 1.0] and first["causal_deg"] == [3.0, 3.0]
    assert out["bins"][-1]["to_sec"] is None and np.allclose(out["bins"][-1]["worse_by_deg"], 0.2)
    split = out["split_at_100s"]
    assert np.allclose(split["before"]["worse_by_deg"], 2.0) and np.allclose(split["after"]["worse_by_deg"], 0.2)
    assert np.isclose(split["before"]["share_of_fixation_windows"] + split["after"]["share_of_fixation_windows"], 1.0)
    with pytest.raises(ValueError, match="windows differ"):
        warmup(dict(ref, fixation=~fixation), causal, 100.0)


def test_the_causal_filter_delay_is_reported_in_milliseconds():
    from scripts.causal_validation import group_delay

    gd = group_delay()["group_delay_ms"]
    assert 12.0 < gd["at_0hz"] < 15.0 and gd["at_0hz"] <= gd["max_below_30hz"]
