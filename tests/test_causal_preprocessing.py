"""
tests/test_causal_preprocessing.py
==================================
The causal versions of the three preprocessing steps that otherwise look ahead
(preprocessing.lowpass_causal, zscore_causal, notch_causal; docs/causal_plan.md):
each is causal (changing future samples never changes past outputs), and at their
defaults the pipeline, its features and its cache fingerprints are what they were.
Synthetic signals only.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
from scipy import signal as sp_signal

from src.config import CFG, _CONFIG_SECTIONS, window_samples
from src.data.schema import Trial

FS = 256.0


@pytest.fixture()
def restore_cfg():
    snapshot = {section: dict(vars(getattr(CFG, section))) for section in _CONFIG_SECTIONS}
    yield CFG
    for section, values in snapshot.items():
        sub = getattr(CFG, section)
        for k, v in values.items():
            setattr(sub, k, v)


def _noisy(n: int, seed: int = 0) -> np.ndarray:
    """Steps (fixations), slow drift, broadband noise and some 50 Hz."""
    rng = np.random.RandomState(seed)
    t = np.arange(n) / FS
    steps = np.repeat(rng.uniform(-200, 200, n // 256 + 1), 256)[:n]
    return steps + 30 * np.sin(2 * np.pi * 0.02 * t) + rng.randn(n) * 5 + 3 * np.sin(2 * np.pi * 50 * t)


def _with_new_future(x: np.ndarray, k: int, seed: int = 1) -> np.ndarray:
    changed = x.copy()
    changed[k:] = _noisy(len(x) - k, seed) * 2 + 500
    return changed


def _cued_trial(n_trials: int = 40, seed: int = 0, mains: float = 0.0) -> Trial:
    """Dataset-2-like recording (cue P1 1 s, P2 1 s, blink interval 2 s) with drift, noise and optional 50 Hz."""
    rng = np.random.RandomState(seed)
    sec = int(FS)
    cs, target = [], []
    for _ in range(n_trials):
        p1, p2 = rng.uniform(-20, 20, 2), rng.uniform(-20, 20, 2)
        cs += [1] * sec + [2] * sec + [3] * 2 * sec
        target += [p1] * sec + [p2] * 3 * sec
    target = np.array(target)
    n = len(cs)
    t = np.arange(n) / FS
    drift = np.linspace(0, 30, n)
    hum = mains * np.sin(2 * np.pi * 50 * t)
    channels = {
        "H": 10 * (target[:, 0] + drift) + rng.randn(n) * 2 + hum,
        "V": 10 * (target[:, 1] - drift) + rng.randn(n) * 2 + hum,
        "ControlSignal": np.array(cs),
    }
    return Trial(subject_id="S1", trial_id="S1_trial", dataset_source="dataset2",
                 montage_type="monopolar", fs=FS, channels=channels, target_angle=target)


def _realtime_config(cfg) -> None:
    """The real-time track's settings, shortened to fit a 160 s recording."""
    pp = cfg.preprocessing
    pp.drift_removal_method, pp.baseline_window_sec, pp.baseline_causal = "robust_line", 20.0, True
    pp.context_baselines = [["robust_mean", 10.0], ["robust_line", 40.0]]
    pp.context_lags_sec = [1.0, 4.0]
    pp.context_range_windows_sec = [20.0]
    pp.context_range_quantiles = [[0.1, 0.9]]
    pp.zscore_recentre = False


def _all_causal(cfg) -> None:
    pp = cfg.preprocessing
    pp.lowpass_causal = pp.zscore_causal = pp.notch_causal = True
    pp.zscore_causal_sec, pp.notch_decision_sec = 60.0, 10.0


# --- the low-pass ----------------------------------------------------------------------------

def test_the_causal_lowpass_is_the_same_butterworth_run_once_forward(restore_cfg):
    from src.preprocessing.filtering import remove_noise

    x = _noisy(20 * int(FS))
    b, a = sp_signal.butter(CFG.preprocessing.filter_order, CFG.preprocessing.lowpass_cutoff_hz / (FS / 2))
    assert np.array_equal(remove_noise(x, FS), sp_signal.filtfilt(b, a, x))  # the default, as before
    causal = remove_noise(x, FS, causal=True)
    assert np.allclose(causal, sp_signal.lfilter(b, a, x, zi=sp_signal.lfilter_zi(b, a) * x[0])[0])
    # started in steady state: a constant input passes unchanged, with no start-up transient
    assert np.allclose(remove_noise(np.full(1000, 7.0), FS, causal=True), 7.0)
    CFG.preprocessing.lowpass_causal = True
    assert np.array_equal(remove_noise(x, FS), causal)


def test_the_causal_lowpass_never_uses_future_samples():
    from src.preprocessing.filtering import remove_noise

    x = _noisy(20 * int(FS))
    full = remove_noise(x, FS, causal=True)
    for k in (1, 100, 2001, len(x) - 1):
        assert np.array_equal(remove_noise(_with_new_future(x, k), FS, causal=True)[:k], full[:k])
        assert np.array_equal(remove_noise(x[: k + 30], FS, causal=True), full[: k + 30])
    # the zero-phase default does look ahead
    k = 2001
    assert not np.allclose(remove_noise(_with_new_future(x, k), FS)[k - 5:k], remove_noise(x, FS)[k - 5:k])


def test_the_causal_lowpass_delays_slow_signals_by_its_group_delay():
    """About 13 ms below 10 Hz for the 4th-order 30 Hz Butterworth at 256 Hz; zero-phase: none."""
    from src.preprocessing.filtering import remove_noise

    t = np.arange(40 * int(FS)) / FS
    x = np.sin(2 * np.pi * 2.0 * t)
    lag = {}
    for causal in (False, True):
        y = remove_noise(x, FS, causal=causal)
        # phase of the 2 Hz component, from the projection on sine and cosine (whole cycles only)
        phase = np.arctan2(np.dot(y, np.cos(2 * np.pi * 2.0 * t)), np.dot(y, np.sin(2 * np.pi * 2.0 * t)))
        lag[causal] = -phase / (2 * np.pi * 2.0) * 1000.0
    assert abs(lag[False]) < 0.01
    assert 12.0 < lag[True] < 15.0


# --- the z-score scale -----------------------------------------------------------------------

def test_running_stats_are_the_statistics_so_far_frozen_after_the_warm_up():
    from src.preprocessing.normalize import running_stats

    x = _noisy(80 * int(FS)) + 40.0
    mean, std = running_stats(x, FS, freeze_sec=30.0)
    n = 30 * int(FS)
    for i in (1, 7, 255, 3000, n - 1):
        assert np.isclose(mean[i], np.mean(x[: i + 1])) and np.isclose(std[i], np.std(x[: i + 1]))
    assert std[0] == 0.0
    assert np.all(std[n:] == std[n - 1]) and np.isclose(std[n - 1], np.std(x[:n]))
    assert np.all(mean[n:] == mean[n - 1])
    assert len(mean) == len(std) == len(x)


@pytest.mark.parametrize("recentre", [False, True])
def test_the_causal_zscore_never_uses_future_samples(restore_cfg, recentre):
    from src.preprocessing.normalize import zscore_per_subject

    CFG.preprocessing.zscore_causal, CFG.preprocessing.zscore_causal_sec = True, 30.0
    CFG.preprocessing.zscore_recentre = recentre
    x = _noisy(80 * int(FS))

    def normalised(h):
        trial = Trial("S1", "S1_trial", "dataset2", "bipolar", FS, channels={"H": h, "V": h[::-1].copy()})
        out, _ = zscore_per_subject([trial], inplace=False)
        assert "zscore_scale" not in trial.metadata  # the input trial is not touched
        return out[0]

    full = normalised(x)
    scale = full.metadata["zscore_scale"]["H"]
    for i in (1, 300, 30 * int(FS) - 1):  # during the warm-up: the statistics of the samples so far
        past = x[: i + 1]
        assert np.isclose(full.channels["H"][i], (x[i] - np.mean(past) * recentre) / np.std(past))
    assert full.channels["H"][0] == 0.0  # no scale yet
    for k in (10, 5000, 30 * int(FS) + 17, len(x) - 3):
        changed = normalised(_with_new_future(x, k))
        assert np.array_equal(changed.channels["H"][:k], full.channels["H"][:k])
        assert np.array_equal(changed.metadata["zscore_scale"]["H"][:k], scale[:k])
    # after the warm-up the scale is the first 30 s's, as the default's is the first 10%'s
    assert np.isclose(scale[-1], np.std(x[: 30 * int(FS)]))
    expected = (x - (np.mean(x[: 30 * int(FS)]) if recentre else 0.0)) / scale[-1]
    assert np.allclose(full.channels["H"][30 * int(FS):], expected[30 * int(FS):])


def test_the_default_zscore_is_unchanged_and_looks_ahead(restore_cfg):
    from src.preprocessing.normalize import zscore_per_subject

    CFG.preprocessing.zscore_recentre = False
    x = _noisy(80 * int(FS))
    trial = Trial("S1", "S1_trial", "dataset2", "bipolar", FS, channels={"H": x, "V": x.copy()})
    out, stats = zscore_per_subject([trial], inplace=False)
    first_10 = x[: len(x) // 10]
    assert stats["H"][("dataset2", "S1")] == (float(np.mean(first_10)), float(np.std(first_10)))
    assert np.array_equal(out[0].channels["H"], x / float(np.std(first_10)))
    assert "zscore_scale" not in out[0].metadata
    # its scale is known only after the first 10%, yet applied from the first sample
    k = len(x) // 20
    changed, _ = zscore_per_subject([Trial("S1", "S1_trial", "dataset2", "bipolar", FS,
                                           channels={"H": _with_new_future(x, k), "V": x.copy()})], inplace=False)
    assert not np.allclose(changed[0].channels["H"][:k], out[0].channels["H"][:k])


# --- the notch -------------------------------------------------------------------------------

def _hum_power(x: np.ndarray) -> float:
    freqs, psd = sp_signal.welch(x, fs=FS, nperseg=int(4 * FS))
    return float(psd[np.argmin(np.abs(freqs - 50.0))])


def test_the_causal_notch_is_decided_from_the_first_seconds_only():
    from src.preprocessing.filtering import causal_notch, has_mains_spike

    rng = np.random.RandomState(0)
    n, k = 60 * int(FS), 10 * int(FS)
    t = np.arange(n) / FS
    clean = rng.randn(n)
    late = clean + 5 * np.sin(2 * np.pi * 50 * t) * (t >= 20.0)
    # mains noise that starts after the decision: the whole recording shows it, the first 10 s do not
    assert has_mains_spike(late, FS) and not has_mains_spike(late[:k], FS)
    assert np.array_equal(causal_notch(late, FS, decision_sec=10.0), late)

    hum = clean + 5 * np.sin(2 * np.pi * 50 * t)
    out = causal_notch(hum, FS, decision_sec=10.0)
    assert np.array_equal(out[:k], hum[:k])  # nothing is known before the decision
    assert _hum_power(out[k:]) < 0.01 * _hum_power(hum[k:])
    # a recording no longer than the decision window is left alone
    assert np.array_equal(causal_notch(hum[:k], FS, decision_sec=10.0), hum[:k])


def test_the_causal_notch_never_uses_future_samples():
    from src.preprocessing.filtering import causal_notch

    rng = np.random.RandomState(0)
    n = 60 * int(FS)
    t = np.arange(n) / FS
    for amplitude in (0.0, 5.0):  # no spike, and a spike from the start
        x = rng.randn(n) + amplitude * np.sin(2 * np.pi * 50 * t)
        full = causal_notch(x, FS, decision_sec=10.0)
        for k in (100, 10 * int(FS) - 1, 10 * int(FS) + 1, 30 * int(FS)):
            changed = x.copy()
            changed[k:] = rng.randn(n - k) * 3 + 9 * np.sin(2 * np.pi * 50 * t[k:])
            assert np.array_equal(causal_notch(changed, FS, decision_sec=10.0)[:k], full[:k])


def test_filter_trial_channels_uses_the_causal_notch_only_when_switched_on(restore_cfg):
    from src.preprocessing.filtering import apply_notch, causal_notch, filter_trial_channels, has_mains_spike, remove_noise

    rng = np.random.RandomState(0)
    t = np.arange(60 * int(FS)) / FS
    x = rng.randn(len(t)) + 40 * np.sin(2 * np.pi * 50 * t)
    low = remove_noise(x, FS)
    assert has_mains_spike(low, FS)
    default = filter_trial_channels({"H": x}, FS, apply_drift=False)["H"]
    assert np.array_equal(default, apply_notch(low, FS))  # as before: whole-recording decision, zero-phase
    CFG.preprocessing.notch_causal = True
    switched = filter_trial_channels({"H": x}, FS, apply_drift=False)["H"]
    assert np.array_equal(switched, causal_notch(low, FS))
    assert not np.array_equal(switched, default)


# --- the whole pipeline ----------------------------------------------------------------------

def test_with_all_three_switches_no_feature_uses_samples_after_its_window(restore_cfg):
    """
    End to end through build_feature_matrix (drift baseline, filters, z-score, engineered, context
    and range features): with the three switches on, changing every signal sample after k leaves the
    feature row of every window that ends by k exactly as it was. With the switches off it does not.
    """
    from src.features.regression_matrix import build_feature_matrix
    from src.preprocessing.filtering import filter_trial_channels

    _realtime_config(CFG)
    _all_causal(CFG)
    trial = _cued_trial(mains=20.0)
    # the notch takes part: the first 10 s show mains noise, so it is applied from then on
    low = filter_trial_channels({"H": trial.channels["H"]}, FS)["H"]
    CFG.preprocessing.notch_causal = False
    assert not np.array_equal(filter_trial_channels({"H": trial.channels["H"]}, FS, auto_notch=False)["H"], low)
    CFG.preprocessing.notch_causal = True

    def rows(k):
        changed = copy.deepcopy(trial)
        for ch in ("H", "V"):
            changed.channels[ch] = _with_new_future(trial.channels[ch], k, seed=k)
        a, b = build_feature_matrix([trial]), build_feature_matrix([changed])
        ends = a["window_start"] + window_samples(FS)
        before = ends <= k
        assert before.sum() > 20 and np.array_equal(a["window_start"], b["window_start"])
        return {block: (a[block][before], b[block][before]) for block in ("engineered", "context", "range")}

    for k in (30 * int(FS) + 13, 90 * int(FS) + 5):  # before and after the z-score's 60 s warm-up
        for block, (a, b) in rows(k).items():
            assert a.shape[1] > 0
            assert np.array_equal(a, b, equal_nan=True), f"{block} features before {k} changed"

    CFG.preprocessing.lowpass_causal = CFG.preprocessing.zscore_causal = CFG.preprocessing.notch_causal = False
    changed = rows(5 * int(FS) + 13)  # inside the first 10%, whose scale the default uses
    assert not all(np.array_equal(a, b, equal_nan=True) for a, b in changed.values())


def test_at_their_defaults_the_switches_leave_cache_fingerprints_alone(restore_cfg):
    import dataclasses

    from src.config import LATER_PREPROCESSING_SETTINGS, preprocessing_fingerprint_settings
    from src.features.regression_matrix import matrix_fingerprint

    settings = preprocessing_fingerprint_settings()
    for name in ("lowpass_causal", "zscore_causal", "zscore_causal_sec", "notch_causal", "notch_decision_sec"):
        assert name in LATER_PREPROCESSING_SETTINGS and name not in settings
    # the payload is exactly the one before these settings existed
    assert settings == {k: v for k, v in dataclasses.asdict(CFG.preprocessing).items()
                        if k not in LATER_PREPROCESSING_SETTINGS}
    trial = _cued_trial(n_trials=3)
    before = matrix_fingerprint([trial])
    seen = {before}
    for name, value in (("lowpass_causal", True), ("zscore_causal", True), ("notch_causal", True)):
        setattr(CFG.preprocessing, name, value)
        assert preprocessing_fingerprint_settings()[name] is True
        seen.add(matrix_fingerprint([trial]))
    assert len(seen) == 4
    CFG.preprocessing.zscore_causal_sec = 50.0
    assert matrix_fingerprint([trial]) not in seen
    for name in ("lowpass_causal", "zscore_causal", "notch_causal"):
        setattr(CFG.preprocessing, name, False)
    CFG.preprocessing.zscore_causal_sec = 100.0
    assert matrix_fingerprint([trial]) == before


def test_nested_cv_labels_causal_runs(restore_cfg):
    from scripts.nested_cv import run_label

    CFG.preprocessing.zscore_recentre = False
    assert run_label("realtime") == "realtime_no_recentre"
    CFG.preprocessing.lowpass_causal = CFG.preprocessing.zscore_causal = CFG.preprocessing.notch_causal = True
    assert run_label("realtime") == "realtime_no_recentre_causal"
    CFG.preprocessing.notch_causal = False
    assert run_label("realtime") == "realtime_no_recentre_causal-lowpass-zscore"
