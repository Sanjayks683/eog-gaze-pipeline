"""
tests/test_known_start_paper.py
===============================
The known-start comparison under the paper's rules (src/evaluation/known_start_paper.py), on
synthetic recordings with monopolar electrodes, cued saccades, blinks and drift.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from src.config import CFG, _CONFIG_SECTIONS
from src.data.schema import Trial
from src.evaluation.known_start import (_fit_estimators, _ms, activate_level, detect_eye_movements, lowpass_hv,
                                        segment_error, training_pairs)
from src.evaluation.known_start_paper import (ONES2, base_estimate, classifier_choice, event_levels, fit_components,
                                              fit_map, prepare, run_paper_protocol)
from src.evaluation.state_space import BYPASS, AxisParams

FS = 256.0


@pytest.fixture()
def restore_cfg():
    snapshot = {section: dict(vars(getattr(CFG, section))) for section in _CONFIG_SECTIONS}
    yield CFG
    for section, values in snapshot.items():
        sub = getattr(CFG, section)
        for k, v in values.items():
            setattr(sub, k, v)


def _recording(seed: int, gain=(15.0, 10.0), noise: float = 2.0, n_trials: int = 200) -> Trial:
    """Cued saccade-saccade-blink trials seen by four electrodes; the eyelid mostly moves the upper one."""
    rng = np.random.RandomState(seed)
    sec = int(FS)
    cs, target = [3] * sec, [np.zeros(2)] * sec
    for _ in range(n_trials):
        p1, p2 = rng.uniform([-20, -12], [20, 12]), rng.uniform([-20, -12], [20, 12])
        cs += [1] * sec + [2] * sec + [3] * 2 * sec
        target += [p1] * sec + [p2] * 3 * sec
    target, cs = np.array(target), np.array(cs)
    n = len(cs)
    lag, k = int(0.2 * FS), int(0.04 * FS)
    gaze = np.r_[np.repeat(target[:1], lag, axis=0), target[:-lag]]
    kernel = np.ones(k) / k
    gaze = np.column_stack([np.convolve(np.pad(g, k, mode="edge"), kernel, "same")[k:-k] for g in gaze.T])
    lid = np.zeros(n)
    width = int(0.25 * FS)
    for onset in np.flatnonzero(np.diff(cs) != 0) + 1:
        if cs[onset] == 3:
            at = onset + int(0.5 * FS)
            lid[at:at + width] += 250.0 * np.sin(np.pi * np.arange(width) / width)
    drift = np.linspace(0, 200, n)
    up = 0.5 * gain[1] * gaze[:, 1] + lid + 0.5 * drift + rng.randn(n) * noise
    down = -0.5 * gain[1] * gaze[:, 1] + 0.1 * lid + 0.5 * drift + rng.randn(n) * noise
    right = 0.5 * gain[0] * gaze[:, 0] + drift + rng.randn(n) * noise
    left = -0.5 * gain[0] * gaze[:, 0] + rng.randn(n) * noise
    channels = {"H": right - left, "V": up - down, "EOG_0": up, "EOG_1": down, "EOG_2": right, "EOG_3": left,
                "ControlSignal": cs}
    return Trial(subject_id=f"S{seed}", trial_id=f"S{seed}_trial", dataset_source="dataset2",
                 montage_type="monopolar", fs=FS, channels=channels, target_angle=target)


def test_a_scale_range_over_the_whole_recording_changes_nothing():
    hv = lowpass_hv(_recording(0, n_trials=30))
    default = detect_eye_movements(hv, FS)
    ranged = detect_eye_movements(hv, FS, scale_range=(0, hv.shape[1]))
    for key, value in default.items():
        assert np.array_equal(value, ranged[key]), key
    part = detect_eye_movements(hv, FS, scale_range=(0, hv.shape[1] // 3))
    assert len(part["onset"]) > 0   # scaled on a third only, it still finds the movements


def test_event_levels_reproduce_the_detectors_own_levels():
    hv = lowpass_hv(_recording(1, n_trials=30))
    ev = detect_eye_movements(hv, FS)
    before, delta = event_levels(hv, ev["onset"], ev["offset"], _ms(CFG.known_start.level_window_ms, FS),
                                 _ms(CFG.known_start.after_gap_ms, FS))
    assert np.array_equal(before, ev["before"]) and np.array_equal(delta, ev["delta"])


def test_the_map_with_the_lower_leave_one_out_error_wins():
    rng = np.random.RandomState(0)
    Y = rng.uniform(-20, 20, (80, 2))
    mixing = rng.randn(4, 2)
    X_mono = Y @ mixing.T + rng.randn(80, 4) * 0.5      # four electrodes, little noise
    X_bip = Y * [15.0, 10.0] + rng.randn(80, 2) * 40.0   # the bipolar pair, much noisier
    A_mono, loo_mono = fit_map(X_mono, Y)
    A_bip, loo_bip = fit_map(X_bip, Y)
    assert A_mono.shape == (2, 4) and A_bip.shape == (2, 2)
    assert (loo_mono < loo_bip).all()
    assert np.abs(X_mono @ A_mono.T - Y).mean() < 0.5


def test_the_classifier_replaces_the_rule_only_where_it_disagrees_less():
    rng = np.random.RandomState(0)
    labels = rng.rand(300) < 0.3
    features = np.column_stack([labels * 3.0 + rng.randn(300) * 0.3, rng.randn(300)])
    wrong_rule = labels ^ (rng.rand(300) < 0.2)
    model, log = classifier_choice(features, labels, wrong_rule)
    assert log["choice"] == "classifier" and (model.predict(features) == labels).mean() > 0.97
    model, log = classifier_choice(features, labels, labels.copy())     # a perfect rule is kept
    assert model is None and log["choice"] == "rule"
    model, log = classifier_choice(features[:20], labels[:20] & False, wrong_rule[:20])
    assert model is None and log["reason"] == "too few labelled events"


def test_the_reference_estimator_is_the_detected_saccade_estimator():
    d = prepare(_recording(2))
    d["levels"] = d["variants"][0]
    activate_level(d, CFG.known_start.level_window_ms)
    fit_windows = d["short"][0]
    A = _fit_estimators(training_pairs(d, fit_windows, ONES2), d, None, None, False)["saccades"]
    comps = fit_components(d, d["ranges"][0], fit_windows)
    assert np.allclose(comps["rule"]["A_bip"], A)
    for w in d["short"][1][:20]:
        idx = w["scored"]
        mine = np.abs(base_estimate(comps["rule"], d, w["start"], w["gaze0"], idx, False) - d["target"][idx]).mean(axis=0)
        assert np.allclose(mine, segment_error(d, [w], A, ONES2, "saccades"))


def _anchor_fn(bias_sd: float = 1.0, seed: int = 0):
    """
    Absolute estimates like a window model's: a new value every 150 ms stride, the true gaze plus a
    slowly varying bias and white noise, NaN in the first 2 s.
    """
    def anchor(trial, d):
        rng = np.random.RandomState(seed)
        n, stride = len(d["target"]), int(0.15 * FS)
        steps = np.arange(0, n, stride)
        bias = np.zeros((len(steps), 2))
        phi = np.exp(-stride / (20.0 * FS))
        for i in range(1, len(steps)):
            bias[i] = phi * bias[i - 1] + np.sqrt(1 - phi ** 2) * bias_sd * rng.randn(2)
        values = d["target"][steps] + bias + 0.3 * rng.randn(len(steps), 2)
        series = values[np.minimum(np.arange(n) // stride, len(steps) - 1)]
        series[: int(2 * FS)] = np.nan
        return np.stack([series] * len(d["ranges"]))
    return anchor


def test_the_anchor_pulls_back_the_error_that_builds_up_over_long_segments(restore_cfg):
    trials = [_recording(seed, gain, noise=15.0) for seed, gain in ((3, (15.0, 10.0)), (4, (10.0, 7.0)))]
    results = run_paper_protocol(trials, anchor_fn=_anchor_fn())
    same = results["same_subject"]
    for length in ("short", "long"):
        for est in ("ref", "blinks", "electrodes", "both", "anchor", "candidate"):
            assert f"{length}_{est}" in same
    ref, cand = same["long_ref"], same["long_candidate"]
    assert cand["excluded_mae_h_deg"] < ref["excluded_mae_h_deg"]
    assert cand["excluded_mae_v_deg"] < ref["excluded_mae_v_deg"]
    assert "saccade_windows_trimmed_mae_h_deg" in same["short_candidate"]
    assert same["long_ref"]["paper_share"] == pytest.approx(0.0583)   # dataset2's published excluded share
    assert sum(results["choices"]["filter_scales_h_v"]["candidate"].values()) == 2 * 6 * 2


def test_the_filter_is_fitted_on_the_tune_part_only(restore_cfg):
    """The anchor is trained on the fit part, so the filter may only learn its errors on the tune part."""
    seen = []

    def record(segments, fs):
        seen.append([seg["start"] for seg in segments])
        bypass = AxisParams(q_jump=1.0, q_drift=0.01, sigma_u=1.0, t_u=1.0, scale=BYPASS)
        return bypass, bypass

    trial = _recording(5)
    ranges = prepare(trial)["ranges"]
    run_paper_protocol([trial], anchor_fn=_anchor_fn(), fit_filter_fn=record)
    # Call order: the (fit, test) permutations, then short / long, then anchor / candidate.
    tune_parts = [next(k for k in range(3) if k not in pair) for pair in itertools.permutations(range(3), 2)]
    expected = [k for k in tune_parts for _ in range(4)]
    assert len(seen) == len(expected)
    for starts, tune in zip(seen, expected):
        lo, hi = ranges[tune]
        assert starts and all(lo <= s < hi for s in starts), tune


def _entry(h: float, v: float, n: int, seed: int) -> dict:
    """A fabricated same-subject summary of one estimator: mean h / v, per-subject values around it."""
    rng = np.random.RandomState(seed)
    jitter = rng.uniform(-0.2, 0.2, (n, 2))
    jitter -= jitter.mean(axis=0)
    per = {f"S{i}": {"all": [h + j[0], v + j[1]], "trimmed": [h + j[0], v + j[1]]} for i, j in enumerate(jitter)}
    return {"mae_h_deg": h, "mae_v_deg": v, "excluded_mae_h_deg": h, "excluded_mae_v_deg": v,
            "excluded_mae_h_sd_deg": 0.3, "excluded_mae_v_sd_deg": 0.3, "per_subject_deg": per,
            "paper_share_mae_h_deg": h, "paper_share_mae_v_deg": v,
            "saccade_windows_trimmed_mae_h_deg": h + 0.5, "saccade_windows_trimmed_mae_v_deg": v + 0.5}


def _results(candidate: dict, ref: dict, anchor: dict = None) -> dict:
    """{dataset: results} with the given (dataset, length) -> (h, v) for the candidate, the anchor and ref."""
    n = {"dataset1": 6, "dataset2": 10, "dataset3": 8, "dataset4": 14}
    anchor = anchor or ref
    out = {}
    for d, subjects in n.items():
        same = {}
        for length in ("short", "long"):
            same[f"{length}_candidate"] = _entry(*candidate[(d, length)], subjects, 1)
            same[f"{length}_anchor"] = _entry(*anchor[(d, length)], subjects, 3)
            same[f"{length}_ref"] = _entry(*ref[(d, length)], subjects, 2)
        out[d] = {"same_subject": same, "choices": {}, "anchor": {"mean_out_of_part_fixation_mae_deg": [4.0, 4.0]}}
    return out


def test_the_rule_needs_every_paper_row_beaten_and_no_harm_on_datasets_1_and_4():
    from scripts.known_start_paper_validation import validate

    keys = [(d, length) for d in ("dataset1", "dataset2", "dataset3", "dataset4") for length in ("short", "long")]
    good = {k: (1.0, 1.2) for k in keys}
    good[("dataset2", "long")], good[("dataset3", "long")] = (4.0, 5.0), (4.0, 5.0)
    ref = {k: (1.0, 1.2) for k in keys}   # ref's long rows (1.0 / 1.2) beat the paper too, but ref is not judged
    out = validate(_results(good, ref))
    candidate = out["decisions"]["candidate"]
    assert out["adopted"] == "candidate" and all(c["met"] for c in candidate["tier_one"].values())
    assert set(candidate["descriptive_against_paper"]) == {f"{d}/{l}/{a}" for d in ("dataset2", "dataset3")
                                                     for l in ("short", "long") for a in "hv"}
    assert "welch_against_paper" not in candidate
    for row in candidate["descriptive_against_paper"].values():
        assert row["inference_status"] == "not_computed_protocols_and_exclusion_masks_not_matched"
        assert row["published_rounded_subject_means_exist"] is True
        assert not ({"p", "p_holm", "t"} & row.keys())
    # Tier 2 is reported, not decisive: saccade windows alone (here 1.50) against the paper's combined 1.51
    assert candidate["tier_two"]["dataset2/short/h"] == {"saccade_windows": 1.5, "paper_combined_best": 1.51,
                                                         "below": True}
    # Dataset 3 long vertical at the paper's 6.10 is not below it
    worse = dict(good)
    worse[("dataset3", "long")] = (4.0, 6.10)
    out = validate(_results(worse, ref, anchor=worse))
    assert out["adopted"] is None and not out["decisions"]["candidate"]["tier_one"]["dataset3/long/v"]["met"]
    # 0.11 deg worse than ref on Dataset 4 breaks the no-harm check
    harm = dict(good)
    harm[("dataset4", "short")] = (1.11, 1.2)
    out = validate(_results(harm, ref, anchor=harm))
    assert out["adopted"] is None and not out["decisions"]["candidate"]["no_harm"]["dataset4/short/h"]["met"]


def test_the_within_subject_fusion_is_judged_only_when_the_candidate_fails():
    """Amendment 1: the order is fixed in advance; the anchor alone is the fallback, never a second pick."""
    from scripts.known_start_paper_validation import validate

    keys = [(d, length) for d in ("dataset1", "dataset2", "dataset3", "dataset4") for length in ("short", "long")]
    ref = {k: (1.0, 1.2) for k in keys}
    passing = dict(ref)
    passing[("dataset2", "long")], passing[("dataset3", "long")] = (4.0, 5.0), (4.0, 5.0)
    failing = dict(passing)
    failing[("dataset3", "long")] = (4.7, 5.0)   # above the paper's 4.64 horizontally
    out = validate(_results(failing, ref, anchor=passing))
    assert out["adopted"] == "anchor" and not out["decisions"]["candidate"]["passes"]
    out = validate(_results(passing, ref, anchor=passing))
    assert out["adopted"] == "candidate"            # both pass: the candidate, as first planned
    out = validate(_results(failing, ref, anchor=failing))
    assert out["adopted"] is None and not out["adopt"]


def test_withdrawn_p_values_are_archived_once_and_marked_invalid(tmp_path):
    import json
    from scripts.known_start_paper_validation import archive_invalid_statistics

    old = {"decisions": {"candidate": {"welch_against_paper": {"row": {"p": 0.01}}}}}
    path = tmp_path / "invalid_welch_archive.json"
    archive_invalid_statistics(old, str(path))
    first = path.read_text()
    archive_invalid_statistics(old, str(path))
    assert path.read_text() == first
    archived = json.loads(first)
    assert archived["status"] == "withdrawn_invalid_for_inference"
    assert archived["invalid_comparisons"]["candidate"]["row"]["p"] == 0.01
