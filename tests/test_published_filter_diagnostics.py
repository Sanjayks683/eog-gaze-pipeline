"""Invariants for reconstruction diagnostics and the isolated numerical correction."""
import numpy as np
import pytest

from src.evaluation.published_dkf_v2 import reset_mode, reset_with_sensitivity


def test_reset_sensitivity_matches_finite_difference_of_state_reset():
    rng = np.random.default_rng(41)
    x, derivative = rng.normal(size=6), rng.normal(size=(6, 4))
    original = derivative.copy()
    for mode in range(3):
        xn, pn, d = reset_with_sensitivity(x, np.eye(6), derivative, mode)
        for k in range(4):
            eps = 1e-6
            plus, _ = reset_mode(x + eps * derivative[:, k], np.eye(6), mode)
            minus, _ = reset_mode(x - eps * derivative[:, k], np.eye(6), mode)
            assert np.allclose(d[:, k], (plus - minus) / (2 * eps), atol=1e-9)
        assert np.allclose(xn, reset_mode(x.copy(), np.eye(6), mode)[0])
        assert np.linalg.eigvalsh(pn).min() >= 0
    assert np.array_equal(derivative, original)


def test_trace_preserves_frozen_synthetic_outcome_and_reads_no_targets():
    from scripts.diagnose_published_filter import trace_segment
    from src.evaluation.published_battery import voltage
    from src.evaluation.published_dkf import run_segment
    from src.evaluation.published_battery import Geometry, opening
    E = np.array([[.01, .032, .03], [.01, .032, -.03], [.01, -.062, 0.], [.01, .062, 0.]])
    G, ZERO = Geometry(.064, .6), np.zeros(3)
    q, qb, rb = np.zeros((3, 6, 6)), np.eye(4) * 1e-4, np.eye(4)
    x, n = np.zeros(6), 24
    x[:2] = np.deg2rad([4., -2.])
    x[4] = opening(x[1])
    alpha = np.array([.7, -.1, .03, .02])
    z = np.tile(voltage(x, E, alpha, ZERO, ZERO, G.array()), (n, 1))
    model = dict(electrodes=E, alpha=alpha, geometry=G.array(), q=q, qb=qb, rb=rb)
    _, _, stats = run_segment(z, x[:2], E, alpha, G.array(), q, qb, rb,
        np.ones(3), 256., np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n))
    traced = trace_segment(z, x[:2], model, np.ones(3), 256.)
    assert traced['stats'] == stats.tolist()
    assert traced['finite_output_samples'] == n
    assert traced['update_calls'] > n


def test_closed_lid_projection_transforms_velocity_covariance_and_sensitivity():
    from src.evaluation.published_dkf_constrained import project_closed_lid
    x = np.array([.1, -.2, 0., 0., -.1, -.03])
    p = np.zeros((6, 6))
    p[4:, 4:] = [[.2, .1], [.1, .1]]
    d = np.arange(24, dtype=float).reshape(6, 4) / 100
    xn, pn, dn = project_closed_lid(x, p, d)
    assert xn[4] == 0.
    assert xn[5] > x[5]
    assert np.array_equal(xn[:4], x[:4])
    assert np.allclose(pn[4], 0.) and np.allclose(dn[4], 0.)
    assert np.linalg.eigvalsh(pn).min() >= -1e-12
    for k in range(4):
        eps = 1e-6
        plus = project_closed_lid(x + eps * d[:, k], p, d)[0]
        minus = project_closed_lid(x - eps * d[:, k], p, d)[0]
        assert np.allclose(dn[:, k], (plus - minus) / (2 * eps), atol=1e-9)
    unchanged = x.copy()
    unchanged[4] = .5
    assert np.array_equal(project_closed_lid(unchanged, p, d)[0], unchanged)


@pytest.mark.parametrize('variant', ['v2', 'constrained'])
def test_long_synthetic_recording_with_repeated_blinks_noise_and_drift(variant):
    from src.evaluation import published_dkf_v2, published_dkf_constrained
    from src.evaluation.published_battery import Geometry, opening, voltage
    kernel = published_dkf_v2 if variant == 'v2' else published_dkf_constrained
    geometry = Geometry(.064, .6).array()
    electrodes = np.array([[.01, .032, .03], [.01, .032, -.03],
                           [.01, -.062, 0.], [.01, .062, 0.]])
    alpha, zero = np.array([.7, -.1, .03, .02]), np.zeros(3)
    q = np.zeros((3, 6, 6))
    gain = np.array([[.5, 0.], [0., .5], [1., 0.], [0., 1.]])
    q[1, :4, :4] = gain @ (np.eye(2) * 1e-5) @ gain.T
    q[0, :2, :2] = q[1, :2, :2] * 1e-6
    q[2, 4:, 4:] = np.array([[.25, .5], [.5, 1.]]) * .001
    n, rng = 8192, np.random.default_rng(42)
    gaze, z = np.zeros((n, 2)), np.zeros((n, 4))
    for onset in range(100, n - 100, 512):
        old, new = gaze[onset - 1].copy(), rng.uniform(-.3, .3, 2)
        gaze[onset:onset + 20] = old + np.linspace(0, 1, 20)[:, None] * (new - old)
        gaze[onset + 20:] = new
    for i, g in enumerate(gaze):
        x = np.zeros(6)
        x[:2], x[4] = g, opening(g[1])
        phase = i % 1024
        if 640 <= phase <= 720:
            x[4] *= 1 - np.sin(np.pi * (phase - 640) / 80)
        z[i] = voltage(x, electrodes, alpha, zero, zero, geometry) + [100., -80., 30., 50.]
    z += np.cumsum(rng.normal(0, .01, (n, 4)), axis=0) + rng.normal(0, .3, (n, 4))
    poses = np.zeros((n, 3))
    pred, labels, stats = kernel.run_segment(z, gaze[0], electrodes, alpha, geometry,
        q, np.eye(4) * 1e-4, np.eye(4), np.array([6., 1., 6.]), 256.,
        poses, poses, np.zeros(n))
    assert stats[3] == 0 and np.isfinite(pred).all()
    assert (labels == 1).any() and (labels == 2).any()


def test_diagnostic_audit_rejects_incomplete_and_falsely_successful_cases(tmp_path):
    import json
    from scripts.review_published_filter_diagnostics import review_variant
    case = dict(stats=[2, 0, 0, 0], start=10, end=30, finite_output_samples=20)
    report = {'source_sha256': 'frozen', 'variant': 'v1', 'cases': {}}
    path = tmp_path / 'S1.json'
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='incomplete'):
        review_variant(tmp_path, 'v1', 'frozen')
    report['cases'] = {f'fit{p}_segment{i}': dict(case) for p in range(3) for i in range(8)}
    report['cases']['fit0_segment0']['finite_output_samples'] = 19
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='false success'):
        review_variant(tmp_path, 'v1', 'frozen')
    report['source_sha256'] = 'changed'
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='stale'):
        review_variant(tmp_path, 'v1', 'frozen')
