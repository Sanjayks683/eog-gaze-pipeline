"""Precompute the exact scale-follow-up features in independent CPU processes.

This only prepares the fingerprinted feature cache. It neither fits models nor inspects scores.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _limit_threads() -> None:
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)


def _extract_chunk(args):
    from src.features.engineered import extract_features_batch
    window, fs, names = args
    return extract_features_batch(window, fs, names)


def parallel_features(X: np.ndarray, fs: float, channel_names=None, workers: int = 4,
                      chunk_size: int = 2048) -> np.ndarray:
    """Same extractor, rows and order as serial; only independent chunks run concurrently."""
    if workers < 1 or chunk_size < 1 or not len(X):
        raise ValueError("Expected nonempty windows and positive worker and chunk counts.")
    chunks = ((X[i:i + chunk_size], fs, channel_names) for i in range(0, len(X), chunk_size))
    with ProcessPoolExecutor(max_workers=workers, initializer=_limit_threads) as executor:
        return np.concatenate(list(executor.map(_extract_chunk, chunks)), axis=0)


def main() -> None:
    from src.config import CFG, load_config_from_yaml
    from src.features.regression_matrix import build_feature_matrix, cached_feature_matrix, load_unified_trials
    from scripts.causal_scale_followup import DATASETS, FREEZE_SEC, REFERENCE
    from scripts.causal_validation import parse_candidate
    from scripts.nested_cv import CAUSAL_SWITCHES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="dataset4")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "reports/experiments/nested_cv" / args.dataset / REFERENCE /
                        "nested_cv_results.json").read_text())
    load_config_from_yaml(str(root / report["config"]))
    pp = CFG.preprocessing
    pp.zscore_recentre = False
    pp.drift_removal_method, pp.baseline_causal = "robust_line", True
    for switch in CAUSAL_SWITCHES:
        setattr(pp, switch, True)
    pp.zscore_causal_sec = FREEZE_SEC
    trials = load_unified_trials()
    windows = sorted({parse_candidate(f["selected"]["fixation"])[0] for f in report["folds"]})
    for window in windows:
        pp.baseline_window_sec = window
        extractor = partial(parallel_features, workers=args.workers)
        cached_feature_matrix(str(root / "data/processed_nested" / args.dataset),
                              f"causal_scale200_{window:g}s", trials,
                              build=lambda t: build_feature_matrix(t, feature_extractor=extractor))
    print(f"Prepared exact features for {args.dataset}", flush=True)


if __name__ == "__main__":
    main()
