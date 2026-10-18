import numpy as np
import pytest

from scripts.causal_scale_followup import check_window_alignment, completed_result


def test_legacy_headline_alignment_and_strict_new_feature_alignment():
    reference = {"y": np.zeros((2, 2)), "subject": np.array(["a", "b"]),
                 "fixation": np.ones(2, bool), "window_start": np.array([0, 38])}
    legacy = {k: v for k, v in reference.items() if k != "window_start"}
    check_window_alignment(reference, legacy, require_starts=False)
    changed = {**reference, "window_start": np.array([1, 39])}
    with pytest.raises(ValueError, match="window_start"):
        check_window_alignment(reference, changed)
    with pytest.raises(ValueError, match="subject"):
        check_window_alignment(reference, {**reference, "subject": np.array(["b", "a"])})


def test_resume_refuses_a_result_with_other_normalization_settings(tmp_path):
    import json
    directory = tmp_path / "reports/experiments/causal_scale200/dataset1"
    directory.mkdir(parents=True)
    (directory / "results.json").write_text(json.dumps({
        "dataset": "dataset1", "xgb_device": "cuda", "scale_freeze_sec": 100.0}))
    with pytest.raises(ValueError, match="settings"):
        completed_result(tmp_path, "dataset1", "cuda")
