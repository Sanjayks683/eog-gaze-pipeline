"""
src/preprocessing/normalize.py
================================
Per-subject z-score normalization.

CRITICAL ORDER: This must be called AFTER drift removal and noise filtering,
and AFTER blink detection. Normalizing before drift removal lets drift dominate
the computed mean/std, corrupting all downstream features.

Correct pipeline order:
  1. remove_baseline_drift()
  2. remove_noise()
  3. get_blink_intervals()
  4. zscore_per_subject()   ← this module
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import CFG
from src.data.schema import Trial
from src.preprocessing.blink import get_rest_segment


def zscore_trial(
    sig: np.ndarray,
    mean: float,
    std: float,
) -> np.ndarray:
    """
    Z-score a signal given pre-computed mean and std.
    If std == 0, returns zero array with a warning.
    """
    if std == 0.0:
        warnings.warn("zscore_trial: std is 0 — returning zeros.")
        return np.zeros_like(sig)
    return (sig - mean) / std


def running_stats(sig: np.ndarray, fs: float, freeze_sec: float = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Past-only z-score statistics, one value per sample: the mean and standard deviation of the
    samples from the recording's start up to and including this one, frozen once freeze_sec have
    elapsed (default CFG.preprocessing.zscore_causal_sec). From then on they are the mean and std
    of the first freeze_sec, as zscore_per_subject's are of the first 10%.
    """
    if freeze_sec is None:
        freeze_sec = CFG.preprocessing.zscore_causal_sec
    x = np.asarray(sig, dtype=np.float64)
    head = x[: max(1, int(round(freeze_sec * fs)))]
    if len(head) == 0:
        return np.zeros(0), np.zeros(0)
    d = head - head[0]  # the variance is shift-invariant; shifting keeps the running sums small
    count = np.arange(1, len(d) + 1)
    mean_d = np.cumsum(d) / count
    std = np.sqrt(np.maximum(np.cumsum(d * d) / count - mean_d ** 2, 0.0))
    mean = mean_d + head[0]
    tail = len(x) - len(head)
    return np.r_[mean, np.full(tail, mean[-1])], np.r_[std, np.full(tail, std[-1])]


def causal_zscore(sig: np.ndarray, fs: float, recentre: bool) -> Tuple[np.ndarray, np.ndarray]:
    """
    (z-scored signal, per-sample scale) from running_stats: each sample uses only itself and earlier
    samples. Where the scale is still 0 (the first sample, or a flat start) the output is 0, as
    zscore_trial's is for a zero std.
    """
    mean, std = running_stats(sig, fs)
    x = np.asarray(sig, dtype=np.float64) - (mean if recentre else 0.0)
    return np.divide(x, std, out=np.zeros_like(x), where=std > 0), std


def subject_key(trial: Trial) -> tuple:
    """
    (dataset, subject) — the identity a scale is computed for. Subject ids such as "S1" repeat
    across datasets, so keying by subject alone would pool different people's recordings when
    several datasets are loaded together.
    """
    return (trial.dataset_source, trial.subject_id)


def compute_rest_stats(
    trials: List[Trial],
    channel: str = "H",
) -> Dict[str, Tuple[float, float]]:
    """
    Compute per-subject mean and std from each subject's own rest segments.

    Parameters
    ----------
    trials  : list of Trial objects (must have channels['H'] and channels['V'])
    channel : which channel to compute stats for ('H' or 'V')

    Returns
    -------
    Dict mapping subject_id → (mean, std)
    """
    subject_segments: Dict[tuple, List[np.ndarray]] = {}

    for trial in trials:
        if channel not in trial.channels:
            continue
        sig = trial.channels[channel]
        rest = get_rest_segment(sig, trial.event_timestamps, trial.fs)
        subject_segments.setdefault(subject_key(trial), []).append(rest)

    stats: Dict[tuple, Tuple[float, float]] = {}
    for subj, segs in subject_segments.items():
        combined = np.concatenate(segs)
        stats[subj] = (float(np.mean(combined)), float(np.std(combined)))

    return stats


def zscore_per_subject(
    trials: List[Trial],
    channels_to_normalize: Optional[List[str]] = None,
    inplace: bool = True,
) -> Tuple[List[Trial], Dict[str, Dict[str, Tuple[float, float]]]]:
    """
    Apply per-subject z-score normalization to all trials.

    Mean and std are computed from each subject's rest segments only
    (pre-saccade periods), not the full trial, to avoid drift or blink
    contamination. With CFG.preprocessing.zscore_recentre off the mean is not
    subtracted: the signal keeps the drift baseline's zero and is divided by
    the std only. With CFG.preprocessing.zscore_causal each recording is instead
    scaled (and re-centred) sample by sample by its own running statistics
    (causal_zscore), and the per-sample scale is stored in
    trial.metadata["zscore_scale"][channel]; stats_dict is still the rest-segment one.

    Parameters
    ----------
    trials                 : list of Trial objects (post-filtering)
    channels_to_normalize  : which channels to normalize (default: ['H', 'V'])
    inplace                : if True, modify channels in-place

    Returns
    -------
    (normalized_trials, stats_dict)
    stats_dict: channel → subject_id → (mean, std) — save these for
                applying the same normalization to test sets.
    """
    if channels_to_normalize is None:
        channels_to_normalize = ["H", "V"]

    stats_dict: Dict[str, Dict[str, Tuple[float, float]]] = {}

    for ch in channels_to_normalize:
        stats_dict[ch] = compute_rest_stats(trials, channel=ch)

    normalized: List[Trial] = []
    for trial in trials:
        t = trial if inplace else _copy_trial(trial)
        for ch in channels_to_normalize:
            if ch not in t.channels:
                continue
            if CFG.preprocessing.zscore_causal:
                # Per recording: the running statistics of a subject's later recordings would need
                # their order. Supplied drift-free channels are not re-centred, as below.
                recentre = CFG.preprocessing.zscore_recentre and ch not in trial.metadata.get("drift_free", {})
                t.channels[ch], scale = causal_zscore(t.channels[ch], t.fs, recentre)
                t.metadata.setdefault("zscore_scale", {})[ch] = scale
                continue
            if subject_key(trial) not in stats_dict[ch]:
                warnings.warn(
                    f"No normalization stats for subject {subject_key(trial)}, channel {ch}. "
                    "Skipping normalization for this trial."
                )
                continue
            mean, std = stats_dict[ch][subject_key(trial)]
            if not CFG.preprocessing.zscore_recentre or ch in trial.metadata.get("drift_free", {}):
                # The drift baseline already sets the signal's zero (a gaze-aware baseline's zero
                # is gaze at the screen centre). Re-centring on the recording's first 10% would
                # subtract whatever gaze offset or start-up transient that stretch happened to hold.
                mean = 0.0
            t.channels[ch] = zscore_trial(t.channels[ch], mean, std)
        normalized.append(t)

    return normalized, stats_dict


def apply_saved_stats(
    trials: List[Trial],
    stats_dict: Dict[str, Dict[str, Tuple[float, float]]],
    channels_to_normalize: Optional[List[str]] = None,
    inplace: bool = True,
) -> List[Trial]:
    """
    Apply pre-computed normalization stats (from training set) to new trials.
    Use this for test/validation sets to prevent leakage.

    Parameters
    ----------
    trials      : list of Trial objects
    stats_dict  : output of zscore_per_subject() on the training set
    channels_to_normalize : default ['H', 'V']
    inplace     : if True, modify channels in-place

    Returns
    -------
    List of normalized Trial objects.
    """
    if channels_to_normalize is None:
        channels_to_normalize = ["H", "V"]

    result: List[Trial] = []
    for trial in trials:
        t = trial if inplace else _copy_trial(trial)
        for ch in channels_to_normalize:
            if ch not in t.channels:
                continue
            if ch not in stats_dict or subject_key(trial) not in stats_dict[ch]:
                warnings.warn(
                    f"No saved stats for subject={subject_key(trial)}, channel={ch}. "
                    "Skipping normalization (test subject not in training set)."
                )
                continue
            mean, std = stats_dict[ch][subject_key(trial)]
            t.channels[ch] = zscore_trial(t.channels[ch], mean if CFG.preprocessing.zscore_recentre else 0.0, std)
        result.append(t)
    return result


def _signal_channel_names(trials: List[Trial]) -> List[str]:
    """
    All EOG signal channels present across trials, in canonical order:
    [H, V] first, then EOG_* sorted. ControlSignal and other non-EOG channels
    are excluded (ControlSignal is a label stream, not an input signal).
    """
    names = {ch for t in trials for ch in t.channels
             if ch in ("H", "V") or ch.startswith("EOG_")}
    ordered = [c for c in ("H", "V") if c in names]
    ordered += sorted(n for n in names if n not in ("H", "V"))
    return ordered


def preprocess_trials(trials: List[Trial]) -> List[Trial]:
    """
    Apply the full preprocessing pipeline to a list of trials in the correct order:
      1. Baseline drift removal (high-pass or polynomial detrend)
      2. Noise filtering (low-pass)
      3. Optional notch at 50 Hz (auto-detected)
      4. Per-subject z-score normalization

    Applies to every EOG signal channel (H, V and any EOG_* monopolar
    channels). Returns preprocessed Trial list (channels modified in-place).
    """
    from src.preprocessing.filtering import filter_trial_channels

    signal_channels = _signal_channel_names(trials)
    print(f"Preprocessing channels: {signal_channels}")

    for trial in trials:
        # A recording can carry its own drift-free channels (trial.metadata["drift_free"], e.g.
        # from a gaze-aware baseline); those skip the configured drift removal.
        supplied = trial.metadata.get("drift_free", {})
        own = {k: v for k, v in trial.channels.items() if k in signal_channels and k not in supplied}
        filtered = filter_trial_channels(own, trial.fs, apply_drift=True, apply_noise=True, auto_notch=True)
        if supplied:
            filtered.update(filter_trial_channels(
                {k: np.asarray(v) for k, v in supplied.items() if k in signal_channels},
                trial.fs, apply_drift=False, apply_noise=True, auto_notch=True))
        trial.channels.update(filtered)

    trials, stats = zscore_per_subject(trials, channels_to_normalize=signal_channels, inplace=True)
    if CFG.preprocessing.zscore_causal:
        # The per-sample scales are in metadata["zscore_scale"]; the first-10% scale is left out so
        # that nothing downstream can use it by mistake.
        return trials
    for trial in trials:
        trial.metadata["zscore_std"] = {
            ch: stats[ch][subject_key(trial)][1]
            for ch in signal_channels if subject_key(trial) in stats[ch]
        }
    return trials


def _copy_trial(trial: Trial) -> Trial:
    """Shallow copy of trial with deep-copied channel arrays and its own metadata dict."""
    import copy
    t = copy.copy(trial)
    t.channels = {k: v.copy() for k, v in trial.channels.items()}
    t.metadata = dict(trial.metadata)
    return t
