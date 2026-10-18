"""Fit-part-only numerical diagnostics; never compute or select on held-out MAE.

The frozen v1 source remains untouched. A Python orchestration clone calls its
compiled update while recording numerical invariants, not gaze accuracy.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import types

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.published_filter_benchmark import digest, segment_manifest, write_json
from src.config import CFG, load_config_from_yaml
from src.evaluation.known_start_paper import prepare
from src.evaluation.published_battery import Geometry
from src.evaluation.published_calibration import calibrate
from src.evaluation import published_dkf as frozen
from src.features.regression_matrix import load_unified_trials


def trace_segment(z, gaze0, model, lam, fs, kernel=frozen):
    """Instrument updates without modifying the frozen implementation or outcomes."""
    recent, rejected = deque(maxlen=12), []
    maxima = {k: 0. for k in ('state_abs', 'baseline_abs', 'derivative_abs',
                             'state_cov_abs', 'baseline_cov_abs')}
    calls = 0
    def update(*args):
        nonlocal calls
        calls += 1
        result = kernel.dual_step(*args)
        x, p, b, pb, d, ll = result
        at = (args[0].ctypes.data - z.ctypes.data) // z.strides[0]
        row = {'sample': int(at), 'mode': int(args[7]), 'old_mode': int(args[6]),
               'age': int(args[8]), 'finite_likelihood': bool(np.isfinite(ll))}
        for key, value in zip(maxima, (x, b, d, p, pb)):
            magnitude = float(np.max(np.abs(value)))
            if np.isfinite(magnitude):
                maxima[key] = max(maxima[key], magnitude)
                row[key] = magnitude
        recent.append(row)
        if not np.isfinite(ll):
            rejected.append({'recent_updates': list(recent),
                             'state_before': args[1].tolist(), 'state_after': x.tolist(),
                             'state_cov_eigenvalues': np.linalg.eigvalsh(p).tolist(),
                             'baseline_cov_eigenvalues': np.linalg.eigvalsh(pb).tolist(),
                             'derivative': d.tolist()})
        return result
    original = getattr(kernel.run_segment, 'py_func', kernel.run_segment)
    env = dict(original.__globals__, dual_step=update)
    traced = types.FunctionType(original.__code__, env, original.__name__, original.__defaults__)
    n = len(z)
    t0 = time.time()
    pred, labels, stats = traced(z, gaze0, model['electrodes'], model['alpha'], model['geometry'],
        model['q'], model['qb'], model['rb'], np.asarray(lam, float), fs,
        np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n))
    return {'stats': stats.tolist(), 'update_calls': calls, 'maxima': maxima,
            'rejections': rejected, 'runtime_sec': time.time() - t0,
            'finite_output_samples': int(np.isfinite(pred).all(axis=1).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject', default='S1')
    parser.add_argument('--parts', nargs='+', type=int, choices=range(3), default=[0])
    parser.add_argument('--variant', choices=('v1', 'v2', 'constrained'), default='v1')
    parser.add_argument('--all-subjects', action='store_true')
    parser.add_argument('--trace-all', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    kernel = frozen
    if args.variant == 'v2':
        from src.evaluation import published_dkf_v2 as kernel
    elif args.variant == 'constrained':
        from src.evaluation import published_dkf_constrained as kernel
    load_config_from_yaml(str(ROOT / 'configs/dataset2_range_causal_weighted.yaml'))
    trials = [t for t in load_unified_trials() if args.all_subjects or t.subject_id == args.subject]
    suffix = '' if args.variant == 'v1' else f'_{args.variant}'
    source = f'src/evaluation/published_dkf{suffix}.py'
    for trial in trials:
        d = prepare(trial)
        raw = Path(CFG.paths.dataset2_dir) / trial.subject_id
        geometry = Geometry(float(loadmat(raw / 'PD.mat')['PD'].item()),
                            float(loadmat(raw / 'Dist_screen.mat')['Dist_screen'].item()))
        out = {'scope': 'fit-part numerical diagnosis only; no held-out errors or accuracy selection',
               'subject': trial.subject_id, 'variant': args.variant, 'source_sha256': digest(ROOT / source),
               'raw_sha256': {p.name: digest(p) for p in sorted(raw.glob('*.mat'))}, 'cases': {}}
        for part in args.parts:
            lo, hi = d['ranges'][part]
            model = calibrate(d['mono'][:, lo:hi].T, d['target'][lo:hi], d['control'][lo:hi],
                              d['fs'], geometry, 10)
            _, segments = segment_manifest(d, 'long', part)
            def examine(item):
                a, b = item['start'], item['end']
                if not lo <= a < b <= hi:
                    raise ValueError('diagnostic segment escapes the calibration part')
                z = np.ascontiguousarray(d['mono'][:, a:b].T)
                n = len(z)
                gaze0 = np.deg2rad(item['gaze0'])
                pred, labels, stats = kernel.run_segment(z, gaze0, model['electrodes'], model['alpha'],
                    model['geometry'], model['q'], model['qb'], model['rb'], np.array([6., 1., 6.]),
                    d['fs'], np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n))
                finite = np.isfinite(pred)
                result = {'stats': stats.tolist(), 'start': a, 'end': b,
                          'finite_output_samples': int(np.isfinite(pred).all(axis=1).sum()),
                          'mode_counts': np.bincount(labels, minlength=3).tolist(),
                          'max_abs_finite_gaze_deg': (float(np.max(np.abs(np.rad2deg(pred[finite]))))
                                                      if finite.any() else None)}
                if stats[3] or args.trace_all:
                    traced = trace_segment(z, gaze0, model, [6., 1., 6.], d['fs'], kernel)
                    if traced['stats'] != result['stats']:
                        raise ValueError('instrumentation changed the outcome')
                    result['trace'] = traced
                return result
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for i, result in enumerate(pool.map(examine, segments)):
                    out['cases'][f'fit{part}_segment{i}'] = result
                    print(f'{trial.subject_id} fit{part} segment{i}: {result["stats"]}', flush=True)
                    write_json(ROOT / f'reports/experiments/published_filter_diagnostics/{args.variant}/{trial.subject_id}.json', out)


if __name__ == '__main__':
    main()
