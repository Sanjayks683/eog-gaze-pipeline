import copy

import numpy as np
import pytest

from scripts.axis_specific_selection import select_axes
from scripts.subject_statistics import compare


def example():
    subjects = np.array(["a", "b"])
    scores = {
        "first": {"fixation_mae_h_deg": 1, "fixation_mae_v_deg": 5},
        "second": {"fixation_mae_h_deg": 4, "fixation_mae_v_deg": 1},
    }
    folds = [{"fold": i, "test_subjects": [s], "inner_scores": copy.deepcopy(scores)}
             for i, s in enumerate(subjects)]
    predictions = {"first": np.array([[10., 99.], [20., 99.]]),
                   "second": np.array([[99., 30.], [99., 40.]])}
    return subjects, folds, predictions


def test_each_axis_uses_its_own_inner_score_and_only_its_outer_predictions():
    subjects, folds, predictions = example()
    pred, choices = select_axes(folds, ["first", "second"], predictions, subjects)
    assert np.array_equal(pred, [[10, 30], [20, 40]])
    assert all(c["selected"] == {"h": "first", "v": "second"} for c in choices)
    # Making the selected model's test predictions terrible must not change selection.
    predictions["first"][:] = -1e6
    _, other = select_axes(folds, ["first", "second"], predictions, subjects)
    assert other == choices


def test_overlapping_or_missing_outer_test_subjects_are_rejected():
    subjects, folds, predictions = example()
    folds[1]["test_subjects"] = ["a"]
    with pytest.raises(ValueError, match="more than one fold"):
        select_axes(folds, ["first", "second"], predictions, subjects)
    with pytest.raises(ValueError, match="exactly one"):
        select_axes(folds[:1], ["first", "second"], predictions, subjects)


def test_identical_paired_scores_have_finite_non_significant_p_values():
    result = compare({"a": [1., 2.], "b": [2., 3.]},
                     {"a": [1., 2.], "b": [2., 3.]}, "same", "same")
    assert result["wilcoxon_p"] == {"h": 1., "v": 1., "mean_hv": 1.}
    with pytest.raises(ValueError, match="same nonempty"):
        compare({"a": [1., 2.]}, {"b": [1., 2.]}, "a", "b")
