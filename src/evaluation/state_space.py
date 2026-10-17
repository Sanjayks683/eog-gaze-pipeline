"""
src/evaluation/state_space.py
=============================
State-space fusion of summed saccades with a cross-subject absolute gaze estimate, as
pre-registered in docs/state_space_plan.md.

The fixed-time-constant fusion in known_start.py low-passes (absolute − saccade sum) with one
time constant per axis. This filter instead models the error of each input, per axis:

  e  the saccade sum's accumulated error. Exactly 0 at the known start; it jumps (variance
     q_jump) at each detected movement, whose displacement is measured with some error, and
     diffuses slowly (q_drift per second) between movements.
  u  the absolute estimate's error. A persistent AR(1) bias (correlation time t_u, stationary
     SD sigma_u) plus a small white part r. The absolute model is computed from the same EOG as
     the saccade sum, so its errors are correlated in time; treating it as white noise would
     make the filter trust consecutive estimates as if they were independent.

Each new absolute estimate observes z = s − x = e − u (+ white noise), and the output is s − ê.
So the filter moves the estimate quickly where a movement has just added uncertainty, holds it
during stable fixations, and leans on the absolute estimate only as far as its own persistence
allows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

# Fraction of the absolute error's variance treated as white noise rather than persistent bias.
WHITE_FRACTION = 0.1
# Scale factors on the absolute error's variance, chosen per axis on the fit data.
NOISE_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
# Revision 2 (docs/state_space_plan_v2.md): an explicit "ignore the absolute estimate"
# candidate, the counterpart of the fixed-time-constant fusion's tau = inf. Without it the
# filter always leaned on the absolute estimate, which cost accuracy on short segments.
BYPASS = float("inf")
SCALE_CANDIDATES = NOISE_SCALES + (BYPASS,)
STATE_SPACE_VERSION = 2
# Lag for the absolute error's autocorrelation, and the bounds on its correlation time.
LAG_SEC = 1.0
T_U_BOUNDS_SEC = (0.5, 600.0)


@dataclass
class AxisParams:
    q_jump: float      # variance added to e at each detected movement (deg^2)
    q_drift: float     # variance added to e per second (deg^2 / s)
    sigma_u: float     # stationary SD of the absolute estimate's error (deg)
    t_u: float         # its correlation time (s)
    scale: float = 1.0  # multiplier on the absolute error's variance, chosen on fit data

    @property
    def var_u(self) -> float:
        return self.scale * (1.0 - WHITE_FRACTION) * self.sigma_u ** 2

    @property
    def r(self) -> float:
        return self.scale * WHITE_FRACTION * self.sigma_u ** 2


def filter_axis(s: np.ndarray, x: np.ndarray, onsets: np.ndarray, fs: float, p: AxisParams,
                r_per_sample: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Fused estimate over one segment, for one axis.

    s, x          (n,) saccade sum and absolute estimate from the known start on (x NaN where
                  there is no estimate yet: no update then).
    onsets        sample offsets, from the segment start, of the detected movements.
    r_per_sample  optional (n,) white-noise variance of the absolute estimate per sample, for
                  the adaptive variant; replaces the constant r at each update.
    """
    if not np.isfinite(p.scale):        # bypass: the saccade sum alone
        return np.asarray(s, dtype=float).copy()
    n = len(s)
    finite = np.isfinite(x)
    new_value = finite & np.r_[True, x[1:] != x[:-1]]
    updates = set(np.flatnonzero(new_value).tolist())
    onsets = onsets[(onsets >= 0) & (onsets < n)].astype(int)
    jumps = set(onsets.tolist())
    events = sorted(updates | jumps)

    mean = np.zeros(2)                          # [e, u]
    cov = np.array([[0.0, 0.0], [0.0, p.var_u]])  # e is known exactly at the known start
    e_hat = np.zeros(n)
    last = 0
    for k in events:
        dt = (k - last) / fs
        if dt > 0:
            cov[0, 0] += p.q_drift * dt
            phi = np.exp(-dt / p.t_u)
            mean[1] *= phi
            cov[1, 1] = phi * phi * cov[1, 1] + p.var_u * (1.0 - phi * phi)
            cov[0, 1] *= phi
            cov[1, 0] *= phi
        e_hat[last:k] = mean[0]                 # causal: the state before this event holds until it
        if k in jumps:
            cov[0, 0] += p.q_jump
        if k in updates:
            r = p.r if r_per_sample is None else float(r_per_sample[k])
            innovation = (s[k] - x[k]) - (mean[0] - mean[1])
            ph = np.array([cov[0, 0] - cov[0, 1], cov[1, 0] - cov[1, 1]])   # P H^T with H = [1, -1]
            gain = ph / (ph[0] - ph[1] + r)
            mean = mean + gain * innovation
            cov = cov - np.outer(gain, ph)
        last = k
    e_hat[last:] = mean[0]
    return s - e_hat


def fit_axis_params(abs_residual: np.ndarray, lag_pairs: np.ndarray, sum_error: np.ndarray,
                    moves_since_start: np.ndarray, seconds_since_start: np.ndarray) -> AxisParams:
    """
    Noise parameters for one axis from fit data only.

    abs_residual   absolute estimate − target at scored fixation samples
    lag_pairs      (m, 2) pairs of those residuals LAG_SEC apart within one segment
    sum_error      saccade sum − target at the same samples, with the movement count and time
                   since the known start at each, for e's jump and drift variances
    """
    from scipy.optimize import nnls

    sigma_u = float(np.std(abs_residual)) if len(abs_residual) > 1 else 1.0
    if len(lag_pairs) > 2 and np.std(lag_pairs[:, 0]) > 0 and np.std(lag_pairs[:, 1]) > 0:
        rho = float(np.corrcoef(lag_pairs[:, 0], lag_pairs[:, 1])[0, 1])
    else:
        rho = 0.0
    t_u = -LAG_SEC / np.log(rho) if 0.0 < rho < 1.0 else T_U_BOUNDS_SEC[0]
    t_u = float(np.clip(t_u, *T_U_BOUNDS_SEC))

    design = np.column_stack([moves_since_start, seconds_since_start]).astype(float)
    if len(design) >= 2 and design.any():
        (q_jump, q_drift), _ = nnls(design, np.asarray(sum_error, float) ** 2)
    else:
        q_jump, q_drift = 1.0, 0.01
    return AxisParams(q_jump=max(float(q_jump), 1e-4), q_drift=max(float(q_drift), 1e-6),
                      sigma_u=max(sigma_u, 1e-3), t_u=t_u)


def select_scales(params: tuple, segments: list, fs: float, candidates: tuple = SCALE_CANDIDATES) -> tuple:
    """
    Per axis, the candidate scale (including the bypass) with the lowest mean error over the
    fit segments. Each segment is a dict with "s" and "x" (n, 2), "onsets", "at" (scored sample
    offsets) and "target" (len(at), 2). The axes are chosen independently, as the fusion time
    constant is.
    """
    chosen = []
    for a in (0, 1):
        errors = []
        for scale in candidates:
            trial = AxisParams(**{**vars(params[a]), "scale": scale})
            per_segment = [np.abs(filter_axis(seg["s"][:, a], seg["x"][:, a], seg["onsets"], fs, trial)[seg["at"]]
                                  - seg["target"][:, a]).mean() for seg in segments]
            errors.append(np.mean(per_segment) if per_segment else np.inf)
        chosen.append(AxisParams(**{**vars(params[a]), "scale": candidates[int(np.argmin(errors))]}))
    return chosen[0], chosen[1]
