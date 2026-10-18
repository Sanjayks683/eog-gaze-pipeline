"""Fit-only calibration of the paper-derived physical DKF (no test scores accepted)."""
from __future__ import annotations

from dataclasses import asdict
import warnings
import numpy as np
from scipy import signal

from src.evaluation.known_start import (BLINK, FIXATION, SACCADE, _runs,
                                        ground_truth_labels, protocol_windows)
from src.evaluation.published_battery import (Geometry, fit_electrodes, fit_blink_parameters,
                                             opening, voltage)


def positive_covariance(x, floor=1e-6):
    """Small relative eigenvalue floor, recorded in the experiment assumptions."""
    a = .5 * (x + x.T)
    vals, vecs = np.linalg.eigh(a)
    return (vecs * np.maximum(vals, max(float(np.max(vals)) * 1e-9, floor))) @ vecs.T


def wavelet_baseline(residual, level):
    import pywt
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        coeff = pywt.wavedec(residual, "db6", mode="symmetric", level=level, axis=0)
    return pywt.waverec([coeff[0]] + [np.zeros_like(c) for c in coeff[1:]], "db6",
                        mode="symmetric", axis=0)[:len(residual)]


def interpolate_blinks(values, labels, fs):
    out = values.copy()
    good = np.ones(len(out), bool)
    for a, b in zip(*_runs(labels == BLINK)):
        good[max(0, a - int(.1 * fs)):min(len(out), b + int(.4 * fs))] = False
    at = np.flatnonzero(good)
    if len(at) < 2:
        raise ValueError("too few non-blink calibration samples")
    for k in range(out.shape[1]):
        out[:, k] = np.interp(np.arange(len(out)), at, out[at, k])
    return out


def calibrate(z, target_deg, control, fs, geometry, level):
    """Calibrate on ONE already-sliced stationary-head fit part.

    Label thresholds, all model parameters and covariances use only these arrays.
    Subject PD and screen distance are acquisition metadata, not test labels.
    Automatic epochs replace the authors' unavailable manual epoch annotations.
    """
    z, target_deg, control = np.asarray(z), np.asarray(target_deg), np.asarray(control)
    if z.shape != (len(control), 4) or target_deg.shape != (len(z), 2) or len(z) < 1000:
        raise ValueError("expected one fit part: (n,4) EOG, (n,2) target and (n,) control")
    if not np.isfinite(z).all() or not np.isfinite(target_deg).all():
        raise ValueError("nonfinite calibration data")
    hv = np.stack([z[:, 3] - z[:, 2], z[:, 0] - z[:, 1]])
    labels = ground_truth_labels(hv, fs, control)
    windows = protocol_windows(labels, control, target_deg, fs)
    saccades = [w for w in windows if w['kind'] == 'saccade' and not w['mistake']]
    blinks = [w for w in windows if w['kind'] == 'blink' and not w['mistake']]
    if len(saccades) < 8 or len(blinks) < 3:
        raise ValueError(f"insufficient fit-part calibration events: {len(saccades)} saccades, {len(blinks)} blinks")
    gaze0, gaze1, before, after, anchors = [], [], [], [], []
    wlen = max(2, int(round(.08 * fs)))
    for w in saccades:
        onset, end = w['response']
        a, b = max(w['start'], onset - wlen), min(w['end'], end + wlen)
        if onset <= a or b <= end:
            continue
        gaze0.append(w['gaze0'])
        gaze1.append(target_deg[w['start']])
        before.append(np.median(z[a:onset], axis=0))
        after.append(np.median(z[end:b], axis=0))
        anchors.append((a, onset, end, b))
    g0, g1, delta = np.deg2rad(gaze0), np.deg2rad(gaze1), np.array(after) - before
    electrodes, electrode_log = fit_electrodes(g0, g1, delta, geometry)

    # TEMoD: align predicted potential steps to the mean channel-velocity peak.
    # Initial electrode fitting on local steps breaks the training-only bootstrap cycle.
    aligned = target_deg.copy()
    for w in windows:
        if w['kind'] != 'saccade':
            continue
        a, b = w['start'], min(w['end'], w['start'] + int(.65 * fs))
        velocity = np.diff(z[a:b], axis=0, prepend=z[a:a + 1])
        peak = a + int(round(np.argmax(np.abs(velocity), axis=0).mean()))
        aligned[a:peak] = w['gaze0']
    expected = np.zeros_like(z)
    for gaze in np.unique(aligned, axis=0):
        x = np.zeros(6)
        x[:2], x[4] = np.deg2rad(gaze), opening(np.deg2rad(gaze[1]))
        expected[np.all(aligned == gaze, axis=1)] = voltage(x, electrodes, np.zeros(4), np.zeros(3), np.zeros(3), geometry.array())
    residual = interpolate_blinks(z - expected, labels, fs)
    baseline = wavelet_baseline(residual, level)
    dedrifted = z - baseline

    fixation_noise = []
    for a, b in zip(*_runs(labels == FIXATION)):
        if b - a >= 8:
            fixation_noise.append(signal.detrend(z[a:b], axis=0, type="linear"))
    if not fixation_noise:
        raise ValueError("no usable fixation epochs for measurement covariance")
    noise = np.vstack(fixation_noise)
    rb = positive_covariance(np.cov(noise, rowvar=False))
    d1, d2 = np.diff(baseline, axis=0)[1:], np.diff(baseline, n=2, axis=0)
    accel = d1 + .5 * d2
    qb = positive_covariance(accel.T @ accel / len(accel), floor=1e-12)

    # Appendix B.3: two-input regression gives continuous training gaze, with
    # acceleration second moments measured only inside detected saccade epochs.
    bip = np.column_stack([dedrifted[:, 3] - dedrifted[:, 2], dedrifted[:, 0] - dedrifted[:, 1]])
    fix = labels == FIXATION
    design = np.column_stack([bip, np.ones(len(bip))])
    weights = np.linalg.lstsq(design[fix], np.deg2rad(aligned[fix]), rcond=None)[0]
    estimated_gaze = design @ weights
    accelerations = []
    for a, b in zip(*_runs(labels == SACCADE)):
        if b - a >= 3:
            accelerations.append(np.diff(estimated_gaze[a:b], n=2, axis=0))
    if not accelerations:
        raise ValueError("no saccade accelerations in the calibration part")
    acc = np.vstack(accelerations)
    gain = np.array([[.5, 0.], [0., .5], [1., 0.], [0., 1.]])
    qs = gain @ (acc.T @ acc / len(acc)) @ gain.T

    blink_data = []
    for w in blinks:
        a, b = w['start'], w['end']
        lo, hi = w['blink']
        pre = z[max(a, lo - wlen):lo]
        if len(pre) == 0:
            continue
        start, end = max(a, lo - wlen), min(b, hi + int(.4 * fs))
        blink_data.append((z[start:end] - np.median(pre, axis=0), np.deg2rad(w['gaze0']), np.zeros(3), np.zeros(3)))
    alpha, qblink, trajectories = fit_blink_parameters(blink_data, electrodes, geometry)
    q = np.zeros((3, 6, 6))
    q[0, :2, :2], q[1, :4, :4], q[2, 4:, 4:] = qs[:2, :2] * 1e-6, qs, qblink
    return {"electrodes": electrodes, "alpha": alpha, "q": q, "qb": qb, "rb": rb,
            "geometry": geometry.array(), "log": {
                "geometry": asdict(geometry), "wavelet_level": int(level),
                "saccade_pairs": len(delta), "blinks": len(blink_data),
                "electrode_fit": electrode_log, "alpha_per_rad": alpha.tolist(),
                "process_diagonal": np.diagonal(q, axis1=1, axis2=2).tolist(),
                "baseline_process_diagonal_uv2": np.diag(qb).tolist(),
                "measurement_diagonal_uv2": np.diag(rb).tolist(),
                "electrode_positions_m": electrodes.tolist(),
            }}
