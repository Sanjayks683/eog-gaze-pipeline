"""
tests/test_gaze_aware.py
========================
The gaze-aware drift baseline on synthetic channels where gaze and drift are known.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing.filtering import remove_baseline_drift
from src.preprocessing.gaze_aware import (delayed, estimate_gains, gaze_aware_baseline, gaze_contribution,
                                          transition_gate)

FS = 64.0
GAIN = np.array([12.0, 4.0])  # µV per degree of H and V on this channel


def _recording(seconds=400, sustained_from=200, offset_deg=15.0, seed=0):
    """Gaze that moves around the screen, then stays to the right; slow drift on top."""
    rng = np.random.RandomState(seed)
    n = int(seconds * FS)
    gaze = np.zeros((n, 2))
    t = 0
    while t < n:
        dwell = int(rng.uniform(1.0, 2.0) * FS)
        if t < sustained_from * FS:
            gaze[t:t + dwell] = rng.uniform(-20, 20, 2)
        else:
            gaze[t:t + dwell] = [offset_deg + rng.uniform(-3, 3), rng.uniform(-10, 10)]
        t += dwell
    drift = np.linspace(0, 300, n) + 80 * np.sin(np.arange(n) / FS / 40)
    x = gaze @ GAIN + drift + rng.randn(n) * 2.0
    return x, gaze, drift


def test_with_no_gaze_term_it_equals_the_pipelines_causal_robust_line():
    x, _, _ = _recording()
    standard = remove_baseline_drift(x, FS, method="robust_line", window_sec=60.0, causal=True)
    ours = x - gaze_aware_baseline(x, np.zeros(len(x)), FS, window_sec=60.0)

    assert np.allclose(ours, standard, atol=1e-9)


def test_a_sustained_gaze_offset_is_kept_instead_of_absorbed():
    x, gaze, _ = _recording()
    late = slice(int(330 * FS), None)  # long after gaze settled on the right
    true_level = gaze[late] @ GAIN

    standard = remove_baseline_drift(x, FS, method="robust_line", window_sec=60.0, causal=True)
    aware = x - gaze_aware_baseline(x, gaze @ GAIN, FS, window_sec=60.0)

    # the standard baseline has followed gaze, so the cleaned level has collapsed toward 0;
    # the gaze-aware one keeps the right-hand offset
    assert np.abs(standard[late] - true_level).mean() > 100
    assert np.abs(aware[late] - true_level).mean() < 15


def test_gated_out_samples_cannot_move_the_baseline():
    x, gaze, _ = _recording()
    corrupted = x.copy()
    corrupted[int(250 * FS):int(260 * FS)] += 5000.0     # a large artefact
    gate = np.ones(len(x), bool)
    gate[int(250 * FS):int(260 * FS)] = False

    clean = gaze_aware_baseline(x, gaze @ GAIN, FS, gate=gate)
    hit = gaze_aware_baseline(corrupted, gaze @ GAIN, FS, gate=gate)

    assert np.allclose(clean, hit)


def test_a_slope_bound_stops_a_wrong_estimate_dragging_the_baseline():
    """
    A wrong gaze estimate drags an unbounded baseline as soon as it dominates the 60 s window
    (here ~360 µV within seconds). A slope bound turns that jump into a slow ramp. Too tight a
    bound would also stop the baseline tracking real drift, so 4 µV/s is used here.
    """
    x, gaze, _ = _recording()
    correct = gaze_aware_baseline(x, gaze @ GAIN, FS)
    wrong = gaze.copy()
    wrong[int(200 * FS):, 0] -= 30.0  # the estimate goes badly wrong from 200 s on
    free = gaze_aware_baseline(x, wrong @ GAIN, FS)
    bounded = gaze_aware_baseline(x, wrong @ GAIN, FS, max_slope_per_sec=4.0)

    dominated = slice(int(230 * FS), int(260 * FS))
    assert np.abs(free[dominated] - correct[dominated]).mean() > 200
    assert np.abs(bounded[dominated] - correct[dominated]).mean() < 40
    step = int(FS // 8)
    assert np.abs(np.diff(bounded[::step])).max() <= 4.0 * step / FS + 1e-9


def test_gains_are_recovered_from_changes_despite_drift():
    x, gaze, _ = _recording()

    assert estimate_gains(x, gaze, FS) == pytest.approx(GAIN, rel=0.05)


def test_gains_are_recovered_when_the_eye_lags_the_gaze_it_is_paired_with():
    """
    The eye follows a cue ~0.25 s late. Paired without that delay, most cue changes meet no
    change in the signal yet and the gain collapses toward zero (by 3-5x on Dataset 2); the
    delay search finds the lag and recovers the gain.
    """
    _, gaze, drift = _recording()
    x = np.nan_to_num(delayed(gaze, int(0.25 * FS))) @ GAIN + drift

    gains, delay = estimate_gains(x, gaze, FS, return_delay=True)

    assert gains == pytest.approx(GAIN, rel=0.05)
    assert delay == int(0.25 * FS)
    assert estimate_gains(x, gaze, FS, lag_sec=0.25, max_delay_sec=0.0)[0] < 0.6 * GAIN[0]  # the old pairing


def test_causal_gains_switch_on_after_the_burn_in_and_converge_to_the_true_ones():
    _, gaze, drift = _recording()
    x = np.nan_to_num(delayed(gaze, int(0.25 * FS))) @ GAIN + drift

    contribution, g = gaze_contribution(x, gaze, FS, causal=True, burn_in_sec=60.0)
    whole, _ = gaze_contribution(x, gaze, FS)

    assert not contribution[: int(60 * FS)].any()                  # plain baseline during the burn-in
    late = slice(int(300 * FS), None)
    true = np.nan_to_num(delayed(gaze, int(0.25 * FS)))[late] @ GAIN
    assert np.abs(contribution[late] - true).mean() < 0.05 * np.abs(true).mean()
    assert np.abs(contribution[late] - whole[late]).mean() < 0.05 * np.abs(whole[late]).mean()
    assert np.allclose(g[late], delayed(gaze, int(0.25 * FS))[late])


def test_causal_gains_never_use_the_future():
    x, gaze, _ = _recording()
    cut = int(250 * FS)
    changed_x, changed_gaze = x.copy(), gaze.copy()
    changed_x[cut:] += np.random.RandomState(1).randn(len(x) - cut) * 500
    changed_gaze[cut:] = -changed_gaze[cut:]

    before, _ = gaze_contribution(x, gaze, FS, causal=True)
    after, _ = gaze_contribution(changed_x, changed_gaze, FS, causal=True)

    assert np.array_equal(before[:cut], after[:cut])
    assert not np.array_equal(before[cut:], after[cut:])


def test_the_gate_closes_after_each_jump_and_where_the_estimate_is_missing():
    gaze = np.zeros((200, 2))
    gaze[100:] = 10.0
    gaze[150:160] = np.nan
    gate = transition_gate(gaze, FS, jump_deg=2.0, hold_sec=0.25)

    assert gate[:100].all()
    assert not gate[100:116].any()          # 0.25 s after the jump
    assert gate[116:150].all()
    assert not gate[150:160].any()


def test_a_supplied_drift_free_channel_replaces_the_configured_drift_removal():
    import copy

    from src.data.schema import Trial
    from src.preprocessing.filtering import filter_trial_channels
    from src.preprocessing.normalize import preprocess_trials

    x, gaze, _ = _recording(seconds=120)
    trial = Trial(subject_id="S1", trial_id="S1_trial", dataset_source="dataset2", montage_type="bipolar",
                  fs=FS, channels={"H": x.copy(), "V": x.copy() * 0.5}, target_angle=gaze)
    supplied = x - 7.0  # any drift-free version of H
    with_hook = copy.deepcopy(trial)
    with_hook.metadata["drift_free"] = {"H": supplied}

    plain = preprocess_trials([copy.deepcopy(trial)])[0]
    hooked = preprocess_trials([with_hook])[0]

    expected_h = filter_trial_channels({"H": supplied}, FS, apply_drift=False)["H"]
    scale = hooked.metadata["zscore_std"]["H"]
    assert not np.allclose(plain.channels["H"], hooked.channels["H"])        # the hook took effect
    assert np.allclose(np.std(hooked.channels["H"]), np.std(expected_h) / scale, rtol=1e-6)
    assert np.allclose(plain.channels["V"], hooked.channels["V"])             # other channels untouched
