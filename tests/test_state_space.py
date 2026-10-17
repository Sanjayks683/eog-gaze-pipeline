"""
tests/test_state_space.py
=========================
The state-space fusion filter on synthetic segments where the right answer is known.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.state_space import AxisParams, filter_axis, fit_axis_params

FS = 32.0


def _segment(n_sec=32, n_moves=16, step_err=1.0, seed=0):
    """True gaze with steps, a saccade sum whose every step carries an error, and the onsets."""
    rng = np.random.RandomState(seed)
    n = int(n_sec * FS)
    onsets = np.sort(rng.choice(np.arange(int(FS), n - int(FS)), n_moves, replace=False))
    gaze = np.zeros(n)
    s = np.zeros(n)
    for k in onsets:
        step = rng.uniform(-15, 15)
        gaze[k:] += step
        s[k:] += step + rng.randn() * step_err
    return gaze, s, onsets


def _windows(values, every=5):
    """Absolute estimates arrive every `every` samples and are held in between."""
    held = values.copy()
    for i in range(len(held)):
        held[i] = values[(i // every) * every]
    return held


def test_the_known_start_is_trusted_until_the_first_movement():
    gaze, s, onsets = _segment()
    x = _windows(gaze + 5.0)  # a badly biased absolute estimate
    p = AxisParams(q_jump=1.0, q_drift=0.01, sigma_u=2.0, t_u=10.0)

    out = filter_axis(s, x, onsets, FS, p)

    assert np.allclose(out[:onsets[0]], s[:onsets[0]])  # no uncertainty yet, so no correction


def test_a_reliable_absolute_estimate_removes_the_accumulated_error():
    gaze, s, onsets = _segment(step_err=1.5)
    x = _windows(gaze + np.random.RandomState(1).randn(len(gaze)) * 0.3)
    p = AxisParams(q_jump=1.5 ** 2, q_drift=1e-4, sigma_u=0.3, t_u=1.0)

    out = filter_axis(s, x, onsets, FS, p)
    late = slice(len(s) // 2, None)

    assert np.abs(out[late] - gaze[late]).mean() < 0.5 * np.abs(s[late] - gaze[late]).mean()


def test_a_useless_absolute_estimate_leaves_the_saccade_sum_alone():
    gaze, s, onsets = _segment()
    x = _windows(gaze + np.random.RandomState(2).randn(len(gaze)) * 30.0)
    p = AxisParams(q_jump=1.0, q_drift=1e-4, sigma_u=1000.0, t_u=1.0)

    out = filter_axis(s, x, onsets, FS, p)

    assert np.abs(out - s).max() < 0.05


def test_a_persistent_bias_is_not_trusted_like_independent_noise():
    """
    The absolute estimate here is off by a constant 4 deg. Modelled as a persistent bias it
    corrupts the estimate less than when the same error is treated as independent noise,
    which is the point of the coloured-noise state.
    """
    gaze, s, onsets = _segment(step_err=0.5)
    x = _windows(gaze + 4.0)
    white = AxisParams(q_jump=0.25, q_drift=1e-4, sigma_u=4.0, t_u=0.01)
    persistent = AxisParams(q_jump=0.25, q_drift=1e-4, sigma_u=4.0, t_u=600.0)

    err_white = np.abs(filter_axis(s, x, onsets, FS, white) - gaze).mean()
    err_persistent = np.abs(filter_axis(s, x, onsets, FS, persistent) - gaze).mean()

    assert err_persistent < err_white


def test_missing_absolute_estimates_mean_no_update():
    gaze, s, onsets = _segment()
    x = np.full(len(gaze), np.nan)
    p = AxisParams(q_jump=1.0, q_drift=0.01, sigma_u=1.0, t_u=5.0)

    assert np.allclose(filter_axis(s, x, onsets, FS, p), s)


def test_noise_parameters_are_recovered_from_fit_data():
    rng = np.random.RandomState(3)
    # absolute error: AR(1) with a 5 s correlation time, sampled at 1 s lags
    phi = np.exp(-1.0 / 5.0)
    u = np.zeros(20000)
    for i in range(1, len(u)):
        u[i] = phi * u[i - 1] + rng.randn() * 2.0 * np.sqrt(1 - phi ** 2)
    pairs = np.column_stack([u[:-1], u[1:]])
    # saccade-sum error: variance 0.5 per movement plus 0.02 per second
    moves = rng.randint(0, 20, 5000)
    secs = rng.uniform(0, 32, 5000)
    sum_err = rng.randn(5000) * np.sqrt(0.5 * moves + 0.02 * secs)

    p = fit_axis_params(u, pairs, sum_err, moves, secs)

    assert p.sigma_u == pytest.approx(2.0, rel=0.1)
    assert p.t_u == pytest.approx(5.0, rel=0.2)
    assert p.q_jump == pytest.approx(0.5, rel=0.2)
    assert p.q_drift == pytest.approx(0.02, abs=0.02)


def test_decision_rule_pairs_subjects_and_counts_improvements():
    from scripts.state_space_decision import mean_hv, paired

    fused = {"per_subject_deg": {f"S{i}": {"all": [3.0 + i, 3.0], "trimmed": [3.0, 3.0]} for i in range(10)}}
    better = {"per_subject_deg": {f"S{i}": {"all": [2.5 + i, 2.9], "trimmed": [3.0, 3.0]} for i in range(10)}}

    out = paired(mean_hv(better), mean_hv(fused))

    assert out["subjects_improved"] == 10 and out["n_subjects"] == 10
    assert out["mean_improvement_deg"] == pytest.approx(0.3)   # (0.5 + 0.1) / 2 per subject
    assert out["wilcoxon_p"] < 0.01
    assert paired(mean_hv(fused), mean_hv(fused))["wilcoxon_p"] == 1.0  # identical: no evidence
