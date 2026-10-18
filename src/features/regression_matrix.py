"""
src/features/regression_matrix.py
==================================
Classical-regression feature matrices built straight from unified trials, for
experiments that need many preprocessing variants (nested cross-validation,
robustness tests) without writing main.py's full processed-data set each time.

It runs the pipeline's own preprocess -> window -> feature code under the current
CFG settings, so a matrix holds the same inputs train_classical would use for that
config: engineered window features, then the context features split into the
baseline/lag block and the rolling-range block.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import tempfile
import time
import warnings
from typing import Callable, Dict, List, Optional

import numpy as np

from src.config import CFG, preprocessing_fingerprint_settings
from src.data.datasets import make_regression_targets
from src.data.loaders import load_all_datasets
from src.data.schema import Trial
from src.data.unify import to_common_schema
from src.features.context import make_context_features
from src.features.engineered import extract_features_batch
from src.preprocessing.normalize import preprocess_trials

FEATURE_BLOCKS = ("engineered", "context", "range", "head")


def load_unified_trials() -> List[Trial]:
    """Raw trials of CFG.data.datasets_to_load, with H and V added."""
    return [to_common_schema(t) for t in load_all_datasets(skip_missing=True)]


def build_feature_matrix(trials: List[Trial], engineered: bool = True,
                         feature_extractor: Optional[Callable] = None) -> Dict[str, np.ndarray]:
    """
    Preprocess copies of `trials` under the current CFG and return plain arrays:
    "engineered", "context" (context baselines + lagged levels), "range" (rolling
    range), "head" (head-pose features; no columns unless context_head_pose), "y"
    (window-mean target angles), "subject", "fixation", "window_start".
    """
    trials = [copy.deepcopy(t) for t in trials]
    raw = [{k: v.copy() for k, v in t.channels.items()} for t in trials]
    trials = preprocess_trials(trials)
    X, y, meta = make_regression_targets(trials)
    fs_values = {m["fs"] for m in meta}
    if len(fs_values) != 1:
        raise ValueError(f"Expected one sampling rate, got {sorted(fs_values)}")
    channel_names = meta[0]["channel_names"]
    ctx = make_context_features(trials, raw, meta)
    pp = CFG.preprocessing
    n_basic = (len(pp.context_baselines) + len(pp.context_lags_sec)) * len(channel_names)
    n_range = len(pp.context_range_windows_sec) * len(pp.context_range_quantiles) * len(channel_names) * 3
    return {
        # engineered=False skips the slow window features when only context blocks are needed
        "engineered": ((feature_extractor or extract_features_batch)(
            X, fs=fs_values.pop(), channel_names=channel_names).astype(np.float32)
                       if engineered else np.zeros((len(meta), 0), dtype=np.float32)),
        "context": ctx[:, :n_basic],
        "range": ctx[:, n_basic:n_basic + n_range],
        "head": ctx[:, n_basic + n_range:],
        "y": y,
        "subject": np.array([m["subject_id"] for m in meta]),
        "fixation": np.array([bool(m["is_fixation"]) for m in meta]),
        "window_start": np.array([m["window_start"] for m in meta]),
    }


def stack_features(matrix: Dict[str, np.ndarray], blocks: List[str]) -> np.ndarray:
    """Concatenate the named feature blocks column-wise."""
    return np.hstack([matrix[b] for b in blocks]).astype(np.float32)


def matrix_fingerprint(trials: List[Trial]) -> str:
    """
    Hash of everything a feature matrix is built from: the preprocessing, segmentation and
    channel settings, and the identity, length and a sample of each trial's H and V. Stored
    in the cache file so a matrix built under different settings or from different data is
    rebuilt instead of silently reused.
    """
    def digest(array) -> str:
        """Short hash of an array's shape and a strided sample of its values."""
        a = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
        sample = a.reshape(len(a), -1)[:: max(1, len(a) // 512)] if a.ndim else a
        return hashlib.sha256(np.array(a.shape).tobytes() + np.nan_to_num(sample).tobytes()).hexdigest()[:12]

    payload = {
        "preprocessing": preprocessing_fingerprint_settings(),
        "segmentation": {k: getattr(CFG.segmentation, k) for k in ("window_ms", "stride_ms", "fixation_settle_ms")},
        "data": dataclasses.asdict(CFG.data),
        # Every channel, the targets and the head pose, not just H and V: a changed label stream,
        # ControlSignal or monopolar channel has to invalidate the cache too.
        "trials": sorted(
            ([t.dataset_source, t.subject_id, t.trial_id,
              {name: digest(values) for name, values in sorted(t.channels.items())},
              None if t.target_angle is None else digest(t.target_angle),
              None if getattr(t, "head_pose", None) is None else digest(t.head_pose)]
             for t in trials),
            key=lambda entry: entry[:3]),
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def save_matrix(path: str, matrix: Dict[str, np.ndarray], fingerprint: str) -> None:
    """Publish a complete cache atomically; readers must never see a partly written archive."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as f:
            temporary = f.name
            np.savez(f, fingerprint=np.array(fingerprint), **matrix)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def load_matrix(path: str, fingerprint: Optional[str]) -> Optional[Dict[str, np.ndarray]]:
    """
    The cached matrix at `path`, or None when it is missing or was built from other settings
    or data (the caller rebuilds). A cache written before fingerprinting is used, with a warning.

    `fingerprint=None` means "whatever is cached", for read-only consumers that score a matrix
    someone else built and never rebuild it themselves.
    """
    if not os.path.isfile(path):
        return None
    with np.load(path) as f:
        found = str(f["fingerprint"]) if "fingerprint" in f.files else None
        matrix = {k: f[k] for k in f.files if k != "fingerprint"}
    if fingerprint is None:
        return matrix
    if found is None:
        warnings.warn(f"{path} predates cache fingerprinting; delete it to rebuild and be sure it matches "
                      "the current settings and data.")
        return matrix
    if found != fingerprint:
        print(f"cache {path} was built from other settings or data ({found} != {fingerprint}); rebuilding")
        return None
    return matrix


def keyed_cache_path(cache_dir: str, prefix: str, fingerprint: str) -> str:
    """Where a matrix is cached: one file per fingerprint, so different settings never share a file."""
    return os.path.join(cache_dir, f"{prefix}_{fingerprint}.npz")


def load_cached_matrix(cache_dir: str, prefix: str, fingerprint: str) -> Optional[Dict[str, np.ndarray]]:
    """
    The matrix cached for this fingerprint, or None. Looks for <prefix>_<fingerprint>.npz, then
    for a <prefix>.npz written before cache files were keyed by fingerprint, which load_matrix
    accepts only when its stored fingerprint matches (or, older still, when it has none).
    """
    keyed = keyed_cache_path(cache_dir, prefix, fingerprint)
    if os.path.isfile(keyed):
        return load_matrix(keyed, fingerprint)
    return load_matrix(os.path.join(cache_dir, f"{prefix}.npz"), fingerprint)


def cached_feature_matrix(cache_dir: str, prefix: str, trials: List[Trial], build=None) -> Dict[str, np.ndarray]:
    """
    build_feature_matrix(trials) under the current CFG, from cache_dir when a matrix with the same
    fingerprint is there, otherwise built and saved as <prefix>_<fingerprint>.npz. Scripts that
    share a prefix with different settings (e.g. realtime_60s under the nested and the known-start
    configs) therefore keep separate files instead of overwriting each other's. `build` replaces
    build_feature_matrix (tests).
    """
    fingerprint = matrix_fingerprint(trials)
    matrix = load_cached_matrix(cache_dir, prefix, fingerprint)
    if matrix is not None:
        print(f"loaded features {prefix} ({fingerprint}) from {cache_dir}")
        return matrix
    t0 = time.time()
    matrix = (build or build_feature_matrix)(trials)
    path = keyed_cache_path(cache_dir, prefix, fingerprint)
    save_matrix(path, matrix, fingerprint)
    print(f"built features {path} ({time.time() - t0:.0f}s)")
    return matrix
