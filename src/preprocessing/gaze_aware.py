"""
src/preprocessing/gaze_aware.py
===============================
Gaze-aware drift baseline (exploratory, not adopted; see docs/gaze_aware_drift.md).

The real-time pipeline subtracts a past-only robust line fitted to the last 60 s of each EOG
channel. That baseline cannot tell drift from a gaze offset that lasts as long as its window:
when gaze stays on one side, the baseline follows it and the cleaned signal returns to zero, so
the model sees centred gaze. The stress test shows the cost: error roughly triples when every
cue is on one side.

Here the baseline is fitted not to the channel itself but to the channel minus its estimated
gaze contribution, so a lasting gaze offset is explained by gaze and left in the cleaned signal:

    contribution_c(t) = k_c . g(t)          k_c: the channel's gain on gaze (per degree, H and V)
    baseline_c        = past-only robust line of (x_c − contribution_c), over gated samples
    cleaned_c         = x_c − baseline_c

g can be the true gaze (an oracle, for the upper bound) or a model's estimate (the real method).
Samples can be excluded from the fit (gate) — around transitions and blinks, where an estimate
is least trustworthy — and the baseline's slope can be bounded, so a wrong estimate cannot drag
it faster than drift ever moves.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BLOCK_HZ = 8.0
# Bumped whenever a change alters the cleaned signal, so cached feature matrices are rebuilt.
# 2: gains over 1 s changes with a fitted gaze-to-signal delay (version 1 used 0.25 s changes
#    with no delay, which underestimated gains 3-5x on Dataset 2, where the eye lags the cue).
GAZE_AWARE_VERSION = 2


def delayed(gaze: np.ndarray, delay: int) -> np.ndarray:
    """gaze delayed by `delay` >= 0 samples (the value at t is gaze[t - delay]); NaN before."""
    out = np.full(gaze.shape, np.nan)
    out[delay:] = gaze[:len(gaze) - delay] if delay else gaze
    return out


def estimate_gains(x: np.ndarray, gaze: np.ndarray, fs: float, lag_sec: float = 1.0,
                   min_change_deg: float = 1.0, max_delay_sec: float = 0.5,
                   return_delay: bool = False):
    """
    The channel's gain on gaze, (2,) per degree of H and V, from changes rather than levels:
    least squares of x(t + lag) − x(t) on g(t + lag) − g(t), where g is gaze delayed by d, over
    the samples where g moved by at least min_change_deg. Changes over a second are immune to
    slow drift and to any offset, so this needs no drift removal first.

    The signal lags the gaze it is paired with: the eye follows a cue after ~0.2 s, and a model's
    estimate is itself delayed by its window. Paired without that delay, most changes in g meet
    no change in x yet and the gain is biased toward zero, so d is searched over
    [0, max_delay_sec] in 1/16 s steps and the d that explains the most variance of the changes
    is kept. d is never negative, so a contribution built from delayed(g, d) stays causal.
    """
    lag = max(1, int(round(lag_sec * fs)))
    dx = x[lag:] - x[:-lag]
    best = (-np.inf, np.zeros(2), 0)
    for d in range(0, int(round(max_delay_sec * fs)) + 1, max(1, int(round(fs / 16)))):
        g = delayed(gaze, d)
        dg = g[lag:] - g[:-lag]
        use = np.isfinite(dx) & np.isfinite(dg).all(axis=1) & (np.abs(dg).max(axis=1) >= min_change_deg)
        if use.sum() < 3:
            continue
        k, *_ = np.linalg.lstsq(dg[use], dx[use], rcond=None)
        ss = ((dx[use] - dx[use].mean()) ** 2).sum()
        r2 = 1 - ((dx[use] - dg[use] @ k) ** 2).sum() / (ss + 1e-12)
        if r2 > best[0]:
            best = (r2, k, d)
    return (best[1], best[2]) if return_delay else best[1]


def gaze_contribution(x: np.ndarray, gaze: np.ndarray, fs: float, causal: bool = False,
                      burn_in_sec: float = 60.0):
    """
    (contribution, g): k . g(t) for a channel x, where g = delayed(gaze, d) and k, d come from
    estimate_gains; the contribution is 0 where g is missing. Both have the length of x.

    causal=False fits one k and d to the whole recording. causal=True refits them for every
    ~8 Hz block from the changes completed before the block starts (running least-squares
    sums, one set per candidate delay), and the contribution is 0 for the first burn_in_sec,
    where the baseline is therefore the plain one.
    """
    if causal:
        return _causal_contribution(x, gaze, fs, burn_in_sec)
    n = min(len(x), len(gaze))
    gains, d = estimate_gains(x[:n], gaze[:n], fs, return_delay=True)
    g = np.full((len(x), 2), np.nan)
    g[:n] = delayed(np.asarray(gaze[:n], dtype=np.float64), d)
    return np.where(np.isfinite(g), g, 0.0) @ gains, g


def _causal_contribution(x: np.ndarray, gaze: np.ndarray, fs: float, burn_in_sec: float,
                         lag_sec: float = 1.0, min_change_deg: float = 1.0, max_delay_sec: float = 0.5):
    """estimate_gains' fit, redone per block from past changes only (see gaze_contribution)."""
    n = min(len(x), len(gaze))
    x = np.asarray(x, dtype=np.float64)
    gaze = np.asarray(gaze[:n], dtype=np.float64)
    lag = max(1, int(round(lag_sec * fs)))
    step = max(1, int(fs // BLOCK_HZ))
    starts = np.arange(0, n, step)
    # the pair (i, i + lag) is complete at i + lag, so a block starting at t uses pairs i <= t − lag
    last_pair = starts - lag
    dx = x[lag:n] - x[:n - lag]
    best_r2 = np.full(len(starts), -np.inf)
    gains = np.zeros((len(starts), 2))
    delay = np.zeros(len(starts), dtype=np.int64)
    for d in range(0, int(round(max_delay_sec * fs)) + 1, max(1, int(round(fs / 16)))):
        g = delayed(gaze, d)
        dg = g[lag:] - g[:-lag]
        use = np.isfinite(dx) & np.isfinite(dg).all(axis=1) & (np.abs(dg).max(axis=1) >= min_change_deg)
        a, b = np.where(use[:, None], dg, 0.0), np.where(use, dx, 0.0)
        terms = np.column_stack([a[:, 0] ** 2, a[:, 0] * a[:, 1], a[:, 1] ** 2,
                                 a[:, 0] * b, a[:, 1] * b, b ** 2, b, use])
        cum = np.vstack([np.zeros(terms.shape[1]), np.cumsum(terms, axis=0)])
        s = cum[np.clip(last_pair + 1, 0, len(cum) - 1)]          # sums over pairs 0..last_pair
        gg = np.stack([s[:, [0, 1]], s[:, [1, 2]]], axis=1)
        gx = s[:, 3:5]
        ok = (s[:, 7] >= 3) & (np.linalg.det(gg) > 1e-9 * (s[:, 0] + s[:, 2]) ** 2 + 1e-12)
        k = np.zeros((len(starts), 2))
        k[ok] = np.linalg.solve(gg[ok], gx[ok][:, :, None])[:, :, 0]
        sst = s[:, 5] - s[:, 6] ** 2 / np.maximum(s[:, 7], 1)
        r2 = np.where(ok, 1 - (s[:, 5] - (k * gx).sum(axis=1)) / (sst + 1e-12), -np.inf)
        better = r2 > best_r2
        best_r2[better], gains[better], delay[better] = r2[better], k[better], d
    on = (starts >= burn_in_sec * fs) & np.isfinite(best_r2)

    block = np.arange(n) // step
    source = np.arange(n) - delay[block]
    g = np.full((len(x), 2), np.nan)
    g[:n][source >= 0] = gaze[source[source >= 0]]
    contribution = np.zeros(len(x))
    k_t = np.where(on[block][:, None], gains[block], 0.0)
    contribution[:n] = (np.where(np.isfinite(g[:n]), g[:n], 0.0) * k_t).sum(axis=1)
    return contribution, g


def gaze_aware_baseline(x: np.ndarray, contribution: np.ndarray, fs: float, window_sec: float = 60.0,
                        clip_mad: float = 3.0, gate: Optional[np.ndarray] = None,
                        max_slope_per_sec: Optional[float] = None) -> np.ndarray:
    """
    Past-only robust-line baseline of (x − contribution), as src/preprocessing/filtering.py's
    causal robust line, but over gated samples only.

    The signal is averaged into ~8 Hz blocks; a block counts only if every sample in it is
    gated in. For each block, the last window_sec of counted blocks give a robust line
    (blocks beyond clip_mad robust SDs from their median dropped), evaluated one block ahead
    and used for the next block. Too few counted blocks: the previous baseline is held. The
    baseline's change per block is bounded by max_slope_per_sec when given.
    """
    n = len(x)
    step = max(1, int(fs // BLOCK_HZ))
    n_blocks = n // step
    residual = np.asarray(x, dtype=np.float64) - np.asarray(contribution, dtype=np.float64)
    if n_blocks < 2:
        return np.full(n, np.nanmean(residual))
    ok = np.isfinite(residual) if gate is None else (np.asarray(gate, bool) & np.isfinite(residual))
    blocks = residual[: n_blocks * step].reshape(n_blocks, step)
    valid = ok[: n_blocks * step].reshape(n_blocks, step).all(axis=1)
    means = np.where(valid, np.nanmean(np.where(np.isfinite(blocks), blocks, np.nan), axis=1), np.nan)
    w = max(2, int(round(window_sec * fs / step)))

    # Before a full window exists, repeat the first counted block, as the pipeline's baseline does.
    first_mean = means[np.flatnonzero(np.isfinite(means))[0]] if np.isfinite(means).any() else 0.0
    padded = np.r_[np.full(w - 1, first_mean), means]
    windows = sliding_window_view(padded, w)
    present = np.isfinite(windows)
    count = present.sum(axis=1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(windows, axis=1, keepdims=True)
        dev = np.abs(windows - med)
        robust_sd = 1.4826 * np.nanmedian(dev, axis=1, keepdims=True) + 1e-12
        keep = present & (dev <= max(clip_mad, 0.68) * robust_sd)
        n_keep = keep.sum(axis=1)
        filled = np.where(keep, windows, 0.0)
        base = filled.sum(axis=1) / n_keep
        t = np.arange(w) - (w - 1) / 2
        t_mean = (keep * t).sum(axis=1) / n_keep
        dt = t - t_mean[:, None]
        slope = (keep * dt * (filled - base[:, None])).sum(axis=1) / ((keep * dt ** 2).sum(axis=1) + 1e-12)
        ahead = base + slope * ((w - 1) / 2 + 1 - t_mean)

    # Hold the last good value where a window has too few counted blocks.
    enough = (n_keep >= max(2, w // 10)) & np.isfinite(ahead)
    first = residual[np.flatnonzero(ok)[0]] if ok.any() else 0.0
    values = np.empty(n_blocks)
    previous = first
    limit = None if max_slope_per_sec is None else max_slope_per_sec * step / fs
    for j in range(n_blocks):
        target = ahead[j] if enough[j] else previous
        if limit is not None:
            target = float(np.clip(target, previous - limit, previous + limit))
        values[j] = previous = target
    # block j's value corrects block j + 1; the first block uses the first counted sample
    return np.repeat(np.r_[first, values], step)[:n]


def transition_gate(gaze: np.ndarray, fs: float, jump_deg: float = 2.0, hold_sec: float = 0.4) -> np.ndarray:
    """
    True where the gaze estimate has been steady: False for hold_sec after any change of more
    than jump_deg between consecutive estimates (a saccade or an unstable estimate), and where it
    is missing.
    """
    finite = np.isfinite(gaze).all(axis=1)
    step = np.r_[0.0, np.abs(np.diff(gaze, axis=0)).max(axis=1)]
    step[~np.isfinite(step)] = 0.0
    jumps = np.flatnonzero(step > jump_deg)
    gate = finite.copy()
    hold = int(round(hold_sec * fs))
    for j in jumps:
        gate[j:j + hold] = False
    return gate
