"""Analytical and synthetic checks; never use EyeCon test errors to tune the new baseline."""
import numpy as np
import pytest

from src.evaluation.published_battery import (Geometry, fit_blink_parameters, fit_electrodes,
    inverse_distances, observation, opening, rotation, voltage, vor_gaze, world_target)
from src.evaluation.published_dkf import dual_step, reset_mode, run_segment, transition

G = Geometry(.064, .6)
E = np.array([[.01, .032, .03], [.01, .032, -.03], [.01, -.062, 0.], [.01, .062, 0.]])
ZERO = np.zeros(3)


def state(gaze=(0., 0.)):
    x = np.zeros(6)
    x[:2], x[4] = gaze, opening(gaze[1])
    return x


def covariances():
    q = np.zeros((3, 6, 6))
    g = np.array([[.5, 0.], [0., .5], [1., 0.], [0., 1.]])
    q[1, :4, :4] = g @ (np.eye(2) * 1e-5) @ g.T
    q[0, :2, :2] = q[1, :2, :2] * 1e-6
    q[2, 4:, 4:] = np.array([[.25, .5], [.5, 1.]]) * .001
    return q, np.eye(4) * 1e-4, np.eye(4)


def test_physical_units_and_vergence():
    dc, dr = inverse_distances(np.zeros(2), E, ZERO, ZERO, G.array())
    assert np.all(dc > 0) and np.all(dr > 0)
    x = state()
    assert np.allclose(voltage(x, E, np.ones(4), ZERO, ZERO, G.array()), G.kappa_uv_m * (dc - dr))
    assert np.isfinite(voltage(x, E, np.zeros(4), ZERO, ZERO, G.array())).all()
    with pytest.raises(ValueError):
        Geometry(64, .6).array()


def test_observation_jacobian_matches_independent_differences():
    x = state(np.deg2rad([12., -8.]))
    x[4] -= .2
    a = np.array([.6, -.1, .03, .05])
    v, j = observation(x, E, a, ZERO, ZERO, G.array())
    for k in range(6):
        plus, minus = x.copy(), x.copy()
        plus[k] += 1e-5
        minus[k] -= 1e-5
        expected = (voltage(plus, E, a, ZERO, ZERO, G.array()) - voltage(minus, E, a, ZERO, ZERO, G.array())) / 2e-5
        assert np.allclose(j[:, k], expected, atol=1e-5)
    assert np.array_equal(j[:, 2:4], np.zeros((4, 2)))


def test_vor_preserves_world_point_with_rotations_and_translations():
    gaze = np.deg2rad([12., -7.])
    pose1 = np.deg2rad([7., -4., 3.])
    pos1 = np.array([.01, -.02, .015])
    after = vor_gaze(gaze, ZERO, ZERO, pose1, pos1, G.array())
    assert np.allclose(rotation(pose1).T @ rotation(pose1), np.eye(3))
    assert np.allclose(world_target(gaze, ZERO, ZERO, G.array()), world_target(after, pose1, pos1, G.array()), atol=1e-10)


def test_electrode_fit_recovers_synthetic_displacements():
    rng = np.random.default_rng(17)
    a, b = rng.uniform(-.3, .3, (35, 2)), rng.uniform(-.3, .3, (35, 2))
    delta = np.stack([voltage(state(y), E, np.zeros(4), ZERO, ZERO, G.array())
                      - voltage(state(x), E, np.zeros(4), ZERO, ZERO, G.array()) for x, y in zip(a, b)])
    fitted, log = fit_electrodes(a, b, delta, G)
    assert max(row['rmse_uv'] for row in log) < 1e-4
    assert np.allclose(fitted, E, atol=1e-5)


def test_blink_calibration_recovers_shunting_and_process_covariance():
    a = np.array([.7, -.12, .04, .02])
    blinks = []
    for gaze in (np.array([0., 0.]), np.deg2rad([12., 8.])):
        x = state(gaze)
        lid = opening(gaze[1]) * (1 - np.sin(np.linspace(0, np.pi, 65)))
        before = voltage(x, E, a, ZERO, ZERO, G.array())
        values = []
        for z in lid:
            x[4] = z
            values.append(voltage(x, E, a, ZERO, ZERO, G.array()) - before)
        blinks.append((np.array(values), gaze, ZERO, ZERO))
    fitted, q, trajectories = fit_blink_parameters(blinks, E, G)
    assert np.allclose(fitted, a, atol=1e-9)
    assert np.linalg.eigvalsh(q).min() > -1e-12
    assert all(abs(z.min()) < 1e-10 for z in trajectories)


def test_dual_update_uses_total_derivative_and_same_innovation():
    q, qb, rb = covariances()
    x = state()
    x, p = reset_mode(x, np.eye(6), 0)
    b, pb, d = np.zeros(4), np.eye(4), np.ones((6, 4)) * .001
    z = voltage(x, E, np.zeros(4), ZERO, ZERO, G.array()) + np.array([1., 2., -1., -2.])
    xn, pn, bn, pbn, dn, ll = dual_step(z, x, p, b, pb, d, 0, 0, 10, 0., E, np.zeros(4), G.array(), ZERO, ZERO, ZERO, ZERO, q, qb, rb, np.ones(3))
    assert np.isfinite(ll) and np.isfinite(xn).all() and np.isfinite(dn).all()
    assert np.linalg.eigvalsh(pn).min() > -1e-10
    assert np.linalg.eigvalsh(pbn).min() > -1e-10
    assert np.allclose(pn[2:], 0.)
    assert not np.allclose(bn, (pb + qb) @ np.linalg.inv(pb + qb + rb) @ (z - voltage(x, E, np.zeros(4), ZERO, ZERO, G.array())))


def test_switching_probabilities_and_expiry():
    for modes in (3, 4):
        for mode in range(modes):
            for age in (0, 40, 60, 100):
                row = transition(mode, age, 0, False, .7, 256., modes)
                assert np.all(row >= 0) and row.sum() == pytest.approx(1.)
    assert transition(2, 100, 15, False, .3, 256., 3)[0] == 1.
    assert transition(1, 100, 0, False, 0., 256., 3)[0] > .99


def test_noise_free_fixation_is_preserved_and_kernel_needs_no_target():
    q, qb, rb = covariances()
    x = state(np.deg2rad([8., -5.]))
    a = np.array([.7, -.1, .03, .02])
    z = np.tile(voltage(x, E, a, ZERO, ZERO, G.array()) + [200., -100., 30., 90.], (150, 1))
    p, labels, stats = run_segment(z, x[:2], E, a, G.array(), q, qb, rb, np.ones(3), 256., np.zeros((150, 3)), np.zeros((150, 3)), np.zeros(150))
    assert stats[3] == 0
    assert np.max(np.abs(p - x[:2])) < 1e-7
    assert stats[0] > 0


def test_synthetic_saccades_and_blink_are_tracked_without_true_modes():
    q, qb, rb = covariances()
    a = np.array([.7, -.1, .03, .02])
    fs, n = 256., 1024
    gaze = np.zeros((n, 2))
    for onset, new in ((51, [15., 7.]), (307, [-10., -6.])):
        old = gaze[onset - 1].copy()
        gaze[onset:onset + 20] = old + np.linspace(0, 1, 20)[:, None] * (np.deg2rad(new) - old)
        gaze[onset + 20:] = np.deg2rad(new)
    z = []
    for i, g in enumerate(gaze):
        x = state(g)
        if 640 <= i <= 720:
            x[4] *= 1 - np.sin(np.pi * (i - 640) / 80)
        z.append(voltage(x, E, a, ZERO, ZERO, G.array()) + [100., -80., 30., 50.])
    p, labels, stats = run_segment(np.array(z), np.zeros(2), E, a, G.array(), q, qb, rb, np.ones(3),
                                   fs, np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n))
    assert stats[3] == 0
    score = np.r_[np.arange(110, 250), np.arange(365, 620), np.arange(800, 1024)]
    assert np.abs(np.rad2deg(p[score] - gaze[score])).mean(axis=0).max() < 1.
    assert (labels == 1).any() and (labels == 2).any()


def test_matching_manifest_and_failures_are_not_silently_omitted():
    from scripts.published_filter_benchmark import aggregate, array_digest
    assert array_digest(np.arange(5)) != array_digest(np.arange(6))
    cases = {}
    for length in ('short', 'long'):
        cases[length] = {'length': length, 'segments': [
            {'candidate_mae_deg': [1., 2.], 'reference_mae_deg': [2., 3.],
             'start': 0, 'physical': {'ok': False, 'mae_deg': None}},
            {'candidate_mae_deg': [1., 2.], 'reference_mae_deg': [2., 3.],
             'start': 10, 'physical': {'ok': True, 'mae_deg': [3., 4.]}}]}
    result = aggregate({'S1': {'cases': cases}})
    assert len(result['failures']) == 2
    assert result['paired_comparison'] == {}
    assert result['per_subject_all_segments']['short']['physical_dkf'] == {}


def test_independent_prediction_audit_detects_corruption(tmp_path):
    from scripts.audit_published_filter_benchmark import audit_subject, cohort_review
    from scripts.published_filter_benchmark import array_digest
    idx, target = np.array([1, 2]), np.zeros((4, 2))
    pred = np.array([[1., 2.], [3., 4.]])
    row = {'n_scored': 2, 'scored_sha256': array_digest(idx), 'start': 0, 'end': 4,
           'physical': {'ok': True, 'mae_deg': [2., 3.], 'diagnostics': {'failure_code': 0}}}
    result = {'subject': 'S1', 'cases': {'test': {'segments': [row]}}}
    path = tmp_path / 'S1_test.npz'
    np.savez_compressed(path, sample_index=idx, predictions=pred, segment_offsets=[0, 2])
    assert audit_subject(result, target, tmp_path)['max_segment_mae_difference_deg'] == 0.
    pred[0, 0] += .5
    np.savez_compressed(path, sample_index=idx, predictions=pred, segment_offsets=[0, 2])
    with pytest.raises(ValueError, match='does not reproduce'):
        audit_subject(result, target, tmp_path)
    reviewed = cohort_review({'per_subject_all_segments': {'long': {
        'candidate': {'S1': [1., 2.], 'S2': [2., 3.]}, 'physical_dkf': {'S1': [1., 2.]}}},
        'failures': [{'case': 'fit0_test1_long'}]})
    assert reviewed['lengths']['long']['methods']['physical_dkf']['full_cohort_mean_mae_deg'] is None
