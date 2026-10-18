import numpy as np
import pytest

from scripts.precompute_scale_followup import parallel_features
from src.features.engineered import extract_features_batch
from src.features.regression_matrix import load_matrix, save_matrix


def test_parallel_feature_values_and_row_order_equal_the_original_extractor():
    X = np.random.RandomState(8).normal(size=(13, 3, 77)).astype(np.float32)
    original = extract_features_batch(X, 256.0)
    parallel = parallel_features(X, 256.0, workers=2, chunk_size=4)
    assert np.array_equal(original, parallel, equal_nan=True)


def test_a_failed_cache_write_preserves_the_previous_complete_file(tmp_path, monkeypatch):
    path = tmp_path / "cache.npz"
    save_matrix(str(path), {"y": np.array([1, 2])}, "old")

    def broken(stream, **kwargs):
        stream.write(b"incomplete")
        raise OSError("disk write failed")

    with monkeypatch.context() as patch:
        patch.setattr(np, "savez", broken)
        with pytest.raises(OSError, match="disk write failed"):
            save_matrix(str(path), {"y": np.array([9, 9])}, "new")
    assert np.array_equal(load_matrix(str(path), "old")["y"], [1, 2])
    assert list(tmp_path.iterdir()) == [path]
