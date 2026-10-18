"""Audit fit-only stability diagnostics and enforce the gate before a larger search."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.published_filter_benchmark import digest, write_json

SOURCES = {'v1': 'src/evaluation/published_dkf.py',
           'v2': 'src/evaluation/published_dkf_v2.py',
           'constrained': 'src/evaluation/published_dkf_constrained.py'}


def review_variant(folder, variant, source_hash):
    """Missing cases, changed source, and incomplete output cannot pass the gate."""
    subjects, failures, rejects, replays = {}, [], 0, 0
    expected = {f'fit{p}_segment{i}' for p in range(3) for i in range(8)}
    for sid in range(1, 11):
        path = Path(folder) / f'S{sid}.json'
        result = json.loads(path.read_text(encoding='utf-8'),
                            parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        if result['source_sha256'] != source_hash or result['variant'] != variant:
            raise ValueError(f'stale implementation: {path}')
        if set(result['cases']) != expected:
            raise ValueError(f'incomplete fit-part diagnostic: {path}')
        subjects[path.stem] = digest(path)
        for name, case in result['cases'].items():
            stats = case['stats']
            n = case['end'] - case['start']
            if not stats[3] and case['finite_output_samples'] != n:
                raise ValueError(f'false success: {path} {name}')
            if 'trace' in case and case['trace']['stats'] != stats:
                raise ValueError(f'trace changed outcome: {path} {name}')
            rejects += stats[1]
            replays += stats[2]
            if stats[3]:
                failures.append({'subject': path.stem, 'case': name, 'failure_code': stats[3]})
    return {'n_subjects': 10, 'n_fit_segment_evaluations': 240,
            'failures': failures, 'n_failures': len(failures),
            'rejected_hypotheses': rejects, 'blink_replays': replays,
            'stability_gate_passed': not failures, 'diagnostic_sha256': subjects,
            'source_sha256': source_hash}


def main():
    folder = ROOT / 'reports/experiments/published_filter_diagnostics'
    review = {name: review_variant(folder / name, name, digest(ROOT / source))
              for name, source in SOURCES.items()}
    frozen = json.loads((ROOT / 'reports/experiments/published_filter_benchmark/dataset2/fixed_modal_v1/S1.json').read_text())
    unchanged = {p: digest(ROOT / p) == value for p, value in frozen['provenance']['source_sha256'].items()}
    if not all(unchanged.values()):
        raise ValueError('a source from the frozen benchmark changed; investigate before claiming preservation')
    write_json(folder / 'review.json', {
        'status': 'completed_fit_only_diagnosis',
        'scope': 'numerical debugging on calibration parts; not held-out accuracy or independent validation',
        'frozen_benchmark_dependencies_unchanged': unchanged,
        'diagnostic_source_sha256': {p: digest(ROOT / p) for p in (
            'scripts/diagnose_published_filter.py', 'scripts/review_published_filter_diagnostics.py',
            'src/evaluation/published_calibration.py', 'src/evaluation/published_battery.py')},
        'diagnostic_source_hash_scope': 'Reviewed tool versions at audit time. Tracing/parallelism and report guards were refined during diagnosis; per-subject hashes identify the unchanged numerical kernels and raw data actually used.',
        'variants': review,
        'large_search_launched': False,
        'decision': 'Do not adopt the constrained extension or launch a full search while calibration stability fails.',
        'known_start_candidate_and_all_existing_headline_results_changed': False,
        'dataset3': 'still needs authors same-session stationary calibration recordings or fitted electrode parameters',
        'inference': 'No new superiority claim; repeated segments are not independent subjects.'})
    print(json.dumps({name: {'evaluations': r['n_fit_segment_evaluations'],
                            'failures': r['n_failures']} for name, r in review.items()}, indent=2))


if __name__ == '__main__':
    main()
