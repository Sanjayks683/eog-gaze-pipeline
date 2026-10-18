"""Physical observation model reconstructed from Barbara et al. (2019, 2021, 2023).

Units: metres, radians, microvolts. See docs/published_filter_benchmark.md for
provenance and explicit reconstruction choices. This is not author-supplied code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

# Optional accelerator is isolated from the established research environment.
try:
    from numba import njit
except ImportError:
    _runtime = Path(__file__).resolve().parents[2] / "data/processed_published_filter/runtime"
    if _runtime.is_dir():
        sys.path.insert(0, str(_runtime))
    try:
        from numba import njit
    except ImportError:
        def njit(*args, **kwargs):
            return lambda f: f


@dataclass(frozen=True)
class Geometry:
    pd_m: float
    screen_m: float
    radius_m: float = 0.012  # Ishida et al. (2015), cited by Barbara (2019).
    kappa_uv_m: float = 25.0  # Barbara (2019), Section II.D.

    def array(self):
        a = np.array([self.pd_m, self.screen_m, self.radius_m, self.kappa_uv_m])
        if not np.isfinite(a).all() or not (0.03 < a[0] < 0.1 and a[1] > 0.1 and 0.005 < a[2] < 0.025):
            raise ValueError("invalid geometry: expected PD/screen/radius in metres")
        return a


# Figure 2, 2021 paper: vector marker centres mapped through the figure axes.
# Source does not print the cubic coefficients; do not label these author coefficients.
LID_POINTS_DEG = np.array([38.55, 42.67, 46.57, 53.35, 56.14, 60.22, 60.86])
LID_COEFF_RAD = np.polyfit(np.deg2rad(np.arange(-30, 31, 10)), np.deg2rad(LID_POINTS_DEG), 3)


@njit(cache=True)
def opening(v):
    # Bound extrapolation only, not the tracked state, outside the figure's support.
    v = min(max(v, -np.pi / 6), np.pi / 6)
    return ((LID_COEFF_RAD[0] * v + LID_COEFF_RAD[1]) * v + LID_COEFF_RAD[2]) * v + LID_COEFF_RAD[3]


@njit(cache=True)
def rotation(pose):
    """BSPC 90 (2024), Eq. 17: yaw +z, pitch and roll follow that paper's signs."""
    y, p, r = pose
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
                     [sp, -cp * sr, cp * cr]])


@njit(cache=True)
def target_vector(gaze):
    return np.array([1., np.tan(gaze[0]), np.tan(gaze[1])])


@njit(cache=True)
def distance(gaze, pose, position, geometry):
    ray = target_vector(gaze)
    denom = np.dot(rotation(pose)[0], ray)
    if denom <= 0.05:
        return np.nan
    return (geometry[1] - position[0]) / denom


@njit(cache=True)
def world_target(gaze, pose, position, geometry):
    return position + distance(gaze, pose, position, geometry) * (rotation(pose) @ target_vector(gaze))


@njit(cache=True)
def vor_gaze(gaze, pose0, position0, pose1, position1, geometry):
    ray = rotation(pose1).T @ (world_target(gaze, pose0, position0, geometry) - position1)
    return np.array([np.arctan2(ray[1], ray[0]), np.arctan2(ray[2], ray[0])])


@njit(cache=True)
def inverse_distances(gaze, electrodes, pose, position, geometry):
    """Corneal and retinal reciprocal distance sums; corrected vergent geometry (2023 Eqs. 1-4)."""
    delta = distance(gaze, pose, position, geometry)
    dc, dr = np.zeros(len(electrodes)), np.zeros(len(electrodes))
    for side in range(2):
        centre = np.array([0., (side * 2 - 1) * geometry[0] / 2, 0.])
        ray = np.array([delta, delta * np.tan(gaze[0]) - centre[1], delta * np.tan(gaze[1])])
        pole = geometry[2] * ray / np.sqrt(np.dot(ray, ray))
        for i in range(len(electrodes)):
            c, r = electrodes[i] - centre - pole, electrodes[i] - centre + pole
            # A finite-distance guard is logged as an implementation choice.
            dc[i] += 1 / max(np.sqrt(np.dot(c, c)), 1e-4)
            dr[i] += 1 / max(np.sqrt(np.dot(r, r)), 1e-4)
    return dc, dr


@njit(cache=True)
def voltage(state, electrodes, alpha, pose, position, geometry):
    dc, dr = inverse_distances(state[:2], electrodes, pose, position, geometry)
    return geometry[3] * ((1 - alpha * (state[4] - opening(state[1]))) * dc - dr)


@njit(cache=True)
def observation(state, electrodes, alpha, pose, position, geometry):
    """Value and central-difference state Jacobian; velocity columns are exactly zero."""
    value = voltage(state, electrodes, alpha, pose, position, geometry)
    jac = np.zeros((len(electrodes), 6))
    eps = 1e-6
    for k in (0, 1, 4):
        plus, minus = state.copy(), state.copy()
        plus[k] += eps
        minus[k] -= eps
        jac[:, k] = (voltage(plus, electrodes, alpha, pose, position, geometry)
                     - voltage(minus, electrodes, alpha, pose, position, geometry)) / (2 * eps)
    return value, jac


@njit(cache=True)
def model_displacements(gaze0, gaze1, e, pose0, position0, pose1, position1, geo):
    out = np.zeros(len(gaze0))
    zero = np.zeros(1)
    for j in range(len(out)):
        a, b = np.zeros(6), np.zeros(6)
        a[:2], b[:2] = gaze0[j], gaze1[j]
        a[4], b[4] = opening(a[1]), opening(b[1])
        out[j] = (voltage(b, e.reshape(1, 3), zero, pose1[j], position1[j], geo)[0]
                  - voltage(a, e.reshape(1, 3), zero, pose0[j], position0[j], geo)[0])
    return out


def fit_electrodes(gaze0, gaze1, displacement_uv, geometry, pose0=None, position0=None,
                   pose1=None, position1=None):
    """2019 Eq. 10, bounded TRF as in 2023 Appendix B.1; no test inputs accepted.

    Inputs are calibration saccades only. Four electrodes ordered as the paper's
    E1/E2/E3/E4, not H/V sign-corrected channels. All target angles in radians.
    """
    gaze0, gaze1, obs = np.asarray(gaze0), np.asarray(gaze1), np.asarray(displacement_uv)
    n = len(gaze0)
    if n < 8 or gaze0.shape != (n, 2) or gaze1.shape != (n, 2) or obs.shape != (n, 4):
        raise ValueError("need at least eight finite calibration saccades with four electrodes")
    if not all(np.isfinite(a).all() for a in (gaze0, gaze1, obs)):
        raise ValueError("nonfinite calibration inputs")
    pose0 = np.zeros((n, 3)) if pose0 is None else np.asarray(pose0)
    pose1 = np.zeros((n, 3)) if pose1 is None else np.asarray(pose1)
    position0 = np.zeros((n, 3)) if position0 is None else np.asarray(position0)
    position1 = np.zeros((n, 3)) if position1 is None else np.asarray(position1)
    geo = geometry.array()
    lower = np.array([[-.075, 0., 0.], [-.075, 0., -.15], [-.075, -.15, -.075], [-.075, 0., -.075]])
    upper = np.array([[.075, .15, .15], [.075, .15, 0.], [.075, 0., .075], [.075, .15, .075]])
    seeds = np.array([[.01, geo[0] / 2, .03], [.01, geo[0] / 2, -.03],
                      [.01, -geo[0] / 2 - .03, 0.], [.01, geo[0] / 2 + .03, 0.]])
    positions, diagnostics = [], []
    for i in range(4):
        def residual(e):
            return model_displacements(gaze0, gaze1, e, pose0, position0, pose1, position1, geo) - obs[:, i]
        fits = []
        for x in (-.015, .01, .035):
            seed = seeds[i].copy()
            seed[0] = x
            fits.append(least_squares(residual, seed, bounds=(lower[i], upper[i]), method="trf", max_nfev=500))
        best = min(fits, key=lambda f: np.dot(f.fun, f.fun))
        positions.append(best.x)
        diagnostics.append({"rmse_uv": float(np.sqrt(np.mean(best.fun ** 2))), "success": bool(best.success),
                            "nfev": int(best.nfev), "bound_hit": bool(np.any(best.active_mask != 0))})
    return np.array(positions), diagnostics


def fit_blink_parameters(blinks, electrodes, geometry):
    """2021 Eqs. 6-8: infer lid trajectories from upper-electrode peaks, then fit shunting.

    Each calibration blink is (voltage minus pre-blink level, fixed gaze in radians,
    pose, position). Local offsets cancel before applying Eq. 6.
    """
    xs, ys, trajectories, upper_alpha = [], [], [], []
    for delta, gaze, pose, position in blinks:
        dc, _ = inverse_distances(gaze, electrodes, pose, position, geometry.array())
        q = -np.asarray(delta) / (geometry.kappa_uv_m * dc)
        lid0 = opening(gaze[1])
        a = -np.min(q[:, 0]) / lid0
        if not np.isfinite(a) or a <= 1e-10:
            continue
        trajectory = lid0 + q[:, 0] / a
        xs.append(trajectory - lid0)
        ys.append(q)
        trajectories.append(trajectory)
        upper_alpha.append(a)
    if not xs:
        raise ValueError("no usable calibration blinks")
    x, y = np.concatenate(xs), np.vstack(ys)
    alpha = np.sum(x[:, None] * y, axis=0) / np.dot(x, x)
    alpha[0] = np.mean(upper_alpha)
    accelerations = np.concatenate([np.diff(z, n=2) for z in trajectories if len(z) > 2])
    g = np.array([.5, 1.])
    return alpha, np.outer(g, g) * np.mean(accelerations ** 2), trajectories
