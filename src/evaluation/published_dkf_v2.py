"""Corrected reconstruction v2; frozen v1 and existing method results are untouched.

Barbara et al., BSPC 86 (2023), Eqs. 6-25 and Appendix A; BSPC 90
(2024) for the optional fourth/VOR model. Reconstruction choices and departures
are enumerated in docs/published_filter_benchmark.md. Not an exact reproduction.
"""
from __future__ import annotations

import numpy as np

from src.evaluation.published_battery import njit, observation, opening, voltage, vor_gaze

VERSION = "paper_derived_dkf_v2"
MAX_BRANCHES = 192


@njit(cache=True)
def reset_with_sensitivity(x, p, derivative, mode):
    """Propagate derivatives through the SAME explicit state reset.

    In particular, blink replay must not carry lid-velocity sensitivity after
    resetting lid velocity to zero. Frozen v1 omitted this at replay completion.
    """
    x, p = reset_mode(x.copy(), p, mode)
    d = derivative.copy()
    if mode != 2:
        d[5] = 0.
    if mode == 0 or mode == 2:
        d[2:4] = 0.
    return x, p, d


@njit(cache=True)
def reset_mode(x, p, mode):
    p = np.zeros((6, 6))
    if mode == 2:
        p[4, 4], p[5, 5] = 1., 1.
        x[2], x[3] = 0., 0.
    else:
        for i in range(2 if mode == 0 else 4):
            p[i, i] = 1.
        x[5] = 0.
        if mode == 0:
            x[2], x[3] = 0., 0.
    return x, p


@njit(cache=True)
def prediction(x, mode, pose0, pos0, pose, pos, geometry):
    f = np.eye(6)
    out = x.copy()
    if mode == 1:
        f[0, 2], f[1, 3] = 1., 1.
    if mode == 2:
        f[4, 5] = 1.
        out = f @ x
    else:
        f[4, :] = 0.
        out = f @ x
        out[4] = x[4]
        if mode == 3:
            gaze = vor_gaze(x[:2], pose0, pos0, pose, pos, geometry)
            out[:2], out[2:4] = gaze, gaze - x[:2]
            f[:4, :] = 0.
            for k in range(2):
                plus, minus = x[:2].copy(), x[:2].copy()
                plus[k] += 1e-6
                minus[k] -= 1e-6
                j = (vor_gaze(plus, pose0, pos0, pose, pos, geometry)
                     - vor_gaze(minus, pose0, pos0, pose, pos, geometry)) / 2e-6
                f[:2, k], f[2:4, k] = j, j
                f[k + 2, k] -= 1.
    return out, f


@njit(cache=True)
def dual_step(z, x, p, b, pb, derivative, old_mode, mode, age, start_v,
              electrodes, alpha, geometry, pose0, pos0, pose, pos, q, qb, rb, lam):
    """2023 A.1-A.17, including the baseline TOTAL-derivative recursion.

    derivative is d x_(t-1|t-1) / d baseline. Both filters use the same
    pre-correction innovation, not an innovation recomputed after the state update.
    """
    if mode != old_mode:
        x, p = reset_mode(x.copy(), p, mode)
        derivative = derivative.copy()
        if mode != 2:
            derivative[5] = 0.
        if mode == 0 or mode == 2:
            derivative[2:4] = 0.
    xp, f = prediction(x, mode, pose0, pos0, pose, pos, geometry)
    coupled = mode != 2 and age >= 2 and abs(xp[1] - start_v) >= np.deg2rad(2.)
    a = alpha if not coupled else np.zeros(4)
    pp = f @ p @ f.T + q[mode]
    bp = pb + qb
    dp = f @ derivative
    v, h = observation(xp, electrodes, a, pose, pos, geometry)
    innovation = z - v - b
    rm = lam[mode] * rb
    s = h @ pp @ h.T + rm
    sign, logdet = np.linalg.slogdet(s)
    if sign <= 0 or not np.isfinite(s).all():
        return x, p, b, pb, derivative, -np.inf
    inv_s = np.linalg.inv(s)
    k = pp @ h.T @ inv_s
    xn = xp + k @ innovation
    # Joseph form equals A.6 in exact arithmetic and better preserves symmetry/PSD.
    j = np.eye(6) - k @ h
    pn = j @ pp @ j.T + k @ rm @ k.T
    hb = np.eye(4) + h @ dp
    sb = hb @ bp @ hb.T + rb
    kb = bp @ hb.T @ np.linalg.inv(sb)
    bn = b + kb @ innovation
    jb = np.eye(4) - kb @ hb
    pbn = jb @ bp @ jb.T + kb @ rb @ kb.T
    dn = dp - k @ hb
    if coupled:
        xn[4] = opening(xn[1])
    ll = -.5 * (4 * np.log(2 * np.pi) + logdet + np.dot(innovation, inv_s @ innovation))
    # Reject divergent hypotheses, rather than clip predictions to target support.
    if not np.isfinite(xn).all() or not np.isfinite(bn).all() or max(abs(xn[0]), abs(xn[1])) > np.deg2rad(85.):
        ll = -np.inf
    return xn, .5 * (pn + pn.T), bn, .5 * (pbn + pbn.T), dn, ll


@njit(cache=True)
def transition(mode, age, crossings, reverse, hm, fs, modes):
    row = np.zeros(modes)
    if mode == 0 or mode == 3:
        row[0], row[1], row[2] = .98, .01, .01
        if modes == 4:
            v = max(1e-6, min(hm, .98 - 1e-6))
            row[0], row[3] = .98 - v, v
    elif mode == 1:
        row[0], row[1], row[2] = .01, .495, .495
        if modes == 4:
            v = max(1e-6, min(hm, .99 - 1e-6))
            row[1], row[2], row[3] = (.99 - v) / 2, (.99 - v) / 2, v
        if age > .2 * fs:
            # Eq. 24: exponentially decaying persistence after 200 ms.
            row[:] = 0.
            row[1] = .1 ** (age - .2 * fs)
            row[0] = 1 - row[1]
            if modes == 4:
                row[3] = max(1e-6, min(hm, .99 - 1e-6))
                row[0] *= 1 - row[3]
                row[1] *= 1 - row[3]
        if modes == 4 and reverse:
            row[1] = 0.
            row /= row.sum()
    else:
        row[0 if crossings >= 15 else 2] = 1.
    return row


@njit(cache=True, nogil=True)
def run_segment(z, gaze0, electrodes, alpha, geometry, q, qb, rb, lam, fs,
                poses, positions, head_probability, repair=True):
    """One known-start segment. No targets or evaluation labels enter this function.

    Bayesian paths contain at most one switch between adaptive pruning events.
    Arrays have a fixed safety ceiling; exhaustion fails visibly, never silently beams.
    Blink-onset repair can retrospectively revise the immediately preceding saccade
    interval, as described in 2023 Section 4.3.3; this is not strict zero-lookahead output.
    Returns sample gaze, mode labels, [prunes, numerical rejects, replays, failure].
    """
    n, modes = len(z), len(lam)
    out = np.full((n, 2), np.nan)
    labels = np.zeros(n, dtype=np.int64)
    stats = np.zeros(4, dtype=np.int64)
    xs, ps = np.zeros((MAX_BRANCHES, 6)), np.zeros((MAX_BRANCHES, 6, 6))
    bs, pbs = np.zeros((MAX_BRANCHES, 4)), np.zeros((MAX_BRANCHES, 4, 4))
    ds = np.zeros((MAX_BRANCHES, 6, 4))
    xs[0, :2], xs[0, 4] = gaze0, opening(gaze0[1])
    xs[0], ps[0] = reset_mode(xs[0], ps[0], 0)
    bs[0] = z[0] - voltage(xs[0], electrodes, alpha, poses[0], positions[0], geometry)
    pbs[0] = np.eye(4) * 1e-5
    md = np.zeros(MAX_BRANCHES, dtype=np.int64)
    age, switch, crossing = md.copy(), md.copy(), md.copy()
    startv = np.zeros(MAX_BRANCHES)
    startv[0] = gaze0[1]
    dipped = np.zeros(MAX_BRANCHES, dtype=np.bool_)
    logp = np.full(MAX_BRANCHES, -np.inf)
    logp[0] = 0.
    origin_x, origin_p, origin_b, origin_pb, origin_d = xs.copy(), ps.copy(), bs.copy(), pbs.copy(), ds.copy()
    origin_t, origin_mode = md.copy(), md.copy()
    reversed_direction = np.zeros(MAX_BRANCHES, dtype=np.bool_)
    count, depth, csw, cb, committed = 1, 0, 0, 0, 0
    saved_t, replay_start, saved_mode = -1, -1, 0
    saved_x, saved_p, saved_b, saved_pb, saved_d = xs[0].copy(), ps[0].copy(), bs[0].copy(), pbs[0].copy(), ds[0].copy()
    for t in range(n):
        nx, np_, nb, npb, nd = np.empty_like(xs), np.empty_like(ps), np.empty_like(bs), np.empty_like(pbs), np.empty_like(ds)
        nm, na, ns, nc = np.zeros_like(md), np.zeros_like(age), np.zeros_like(switch), np.zeros_like(crossing)
        nv, nl, ni = np.zeros_like(startv), np.full_like(logp, -np.inf), np.zeros_like(dipped)
        nox, nop, nob, nopb, nod = np.empty_like(origin_x), np.empty_like(origin_p), np.empty_like(origin_b), np.empty_like(origin_pb), np.empty_like(origin_d)
        not_, nom, nr = origin_t.copy(), origin_mode.copy(), reversed_direction.copy()
        new_count = 0
        prev = max(0, t - 1)
        for i in range(count):
            row = transition(md[i], age[i], crossing[i], reversed_direction[i], head_probability[t], fs, modes)
            for mode in range(modes):
                changed = mode != md[i]
                if row[mode] <= 0 or (changed and switch[i] != 0):
                    continue
                if new_count >= MAX_BRANCHES:
                    stats[3] = 1
                    return out, labels, stats
                a = 1 if changed else age[i] + 1
                sv = xs[i, 1] if changed else startv[i]
                x, p, b, pb, d, ll = dual_step(z[t], xs[i], ps[i], bs[i], pbs[i], ds[i], md[i], mode,
                                               a, sv, electrodes, alpha, geometry, poses[prev], positions[prev],
                                               poses[t], positions[t], q, qb, rb, lam)
                if not np.isfinite(ll):
                    stats[1] += 1
                    continue
                j = new_count
                nx[j], np_[j], nb[j], npb[j], nd[j] = x, p, b, pb, d
                nm[j], na[j], ns[j], nv[j] = mode, a, switch[i] + int(changed), sv
                nox[j], nop[j], nob[j], nopb[j], nod[j] = origin_x[i], origin_p[i], origin_b[i], origin_pb[i], origin_d[i]
                not_[j], nom[j] = origin_t[i], origin_mode[i]
                if changed:
                    nox[j], nop[j], nob[j], nopb[j], nod[j] = xs[i], ps[i], bs[i], pbs[i], ds[i]
                    not_[j], nom[j] = t, md[i]
                nr[j] = mode == 1 and np.any((x[:2] - xs[i, :2]) * xs[i, 2:4] < 0)
                nc[j] = 0 if changed else crossing[i]
                if mode == 2 and xs[i, 5] * x[5] < 0:
                    nc[j] += 1
                ni[j] = (False if changed else dipped[i]) or x[4] < opening(x[1]) - np.deg2rad(30.)
                nl[j] = logp[i] + np.log(row[mode]) + ll
                new_count += 1
        if new_count == 0:
            stats[3] = 2
            return out, labels, stats
        xs, ps, bs, pbs, ds = nx, np_, nb, npb, nd
        md, age, switch, crossing, startv, dipped = nm, na, ns, nc, nv, ni
        origin_x, origin_p, origin_b, origin_pb, origin_d = nox, nop, nob, nopb, nod
        origin_t, origin_mode, reversed_direction = not_, nom, nr
        count = new_count
        top = np.max(nl[:count])
        prob = np.exp(nl[:count] - top)
        prob /= prob.sum()
        logp[:count] = np.log(np.maximum(prob, 1e-300))
        best = np.argmax(prob)
        out[t], labels[t] = xs[best, :2], md[best]
        depth += 1
        prune = depth >= 4 and (prob[best] > .5 or depth >= 8)
        if prune and switch[best] and age[best] < 4:
            csw += 1
            prune = csw >= 10
            if prune:
                eligible = np.where(switch[:count] == 0)[0]
                if len(eligible):
                    best = eligible[np.argmax(prob[eligible])]
                else:
                    prune = False
        if prune and switch[best] and md[best] == 2 and not dipped[best]:
            cb += 1
            prune = cb >= 26 or age[best] >= 30
            if prune:
                eligible = np.where((md[:count] != 2) & ((switch[:count] == 0) | (age[:count] >= 4)))[0]
                if modes == 4:
                    want_vor = head_probability[t] >= .5
                    preferred = eligible[(md[eligible] == 3) if want_vor else (md[eligible] != 3)]
                    if len(preferred):
                        eligible = preferred
                if len(eligible):
                    best = eligible[np.argmax(prob[eligible])]
                else:
                    prune = False
        if prune:
            next_mode = md[best]
            if next_mode == 1 and committed != 1:
                saved_t = origin_t[best]
                saved_x, saved_p = origin_x[best].copy(), origin_p[best].copy()
                saved_b, saved_pb, saved_d = origin_b[best].copy(), origin_pb[best].copy(), origin_d[best].copy()
                saved_mode = origin_mode[best]
            if next_mode == 2 and committed == 1:
                replay_start = saved_t
            if repair and committed == 2 and next_mode == 0 and replay_start >= 0:
                x, p, b, pb, d = saved_x.copy(), saved_p.copy(), saved_b.copy(), saved_pb.copy(), saved_d.copy()
                for u in range(replay_start, t + 1):
                    v = max(0, u - 1)
                    x, p, b, pb, d, ll = dual_step(z[u], x, p, b, pb, d, saved_mode if u == replay_start else 2,
                                                  2, u - replay_start + 1, x[1], electrodes, alpha, geometry,
                                                  poses[v], positions[v], poses[u], positions[u], q, qb, rb, lam)
                    if not np.isfinite(ll):
                        stats[3] = 3
                        return out, labels, stats
                    out[u], labels[u] = x[:2], 2
                xs[best], ps[best], d = reset_with_sensitivity(x, p, d, 0)
                bs[best], pbs[best], ds[best] = b, pb, d
                stats[2] += 1
                replay_start = -1
            elif next_mode not in (1, 2):
                replay_start = -1
            xs[0], ps[0], bs[0], pbs[0], ds[0] = xs[best].copy(), ps[best].copy(), bs[best].copy(), pbs[best].copy(), ds[best].copy()
            md[0], age[0], crossing[0], startv[0], dipped[0] = md[best], age[best], crossing[best], startv[best], dipped[best]
            origin_x[0], origin_p[0], origin_b[0], origin_pb[0], origin_d[0] = origin_x[best].copy(), origin_p[best].copy(), origin_b[best].copy(), origin_pb[best].copy(), origin_d[best].copy()
            origin_t[0], origin_mode[0], reversed_direction[0] = origin_t[best], origin_mode[best], reversed_direction[best]
            switch[0], logp[0] = 0, 0.
            count, depth, csw, cb, committed = 1, 0, 0, 0, next_mode
            out[t], labels[t] = xs[0, :2], md[0]
            stats[0] += 1
    return out, labels, stats
