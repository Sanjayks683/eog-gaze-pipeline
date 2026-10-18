"""Evaluate separate H/V configuration selection using saved nested-CV inner scores.

No model is refitted and no outer-test errors are used to select configurations.
All datasets have informed development: this is an exploratory evaluation of a
new selection policy, not independent confirmation. Existing results are untouched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.nested_cv import evaluate
from scripts.subject_statistics import compare

DATASETS = ("dataset1", "dataset2", "dataset3", "dataset4")
RUNS = ("realtime_no_recentre", "offline", "realtime_no_recentre_causal")


def select_axes(folds: list, names: list, predictions: dict, subjects: np.ndarray,
                criterion: str = "fixation") -> tuple:
    """Pure selection: no target arrays or outer-test performance enter this function."""
    if criterion not in ("fixation", "rmse") or not names or len(set(names)) != len(names):
        raise ValueError("Expected unique candidates and a fixation or rmse criterion.")
    n = len(subjects)
    out, assigned = np.full((n, 2), np.nan), np.zeros(n, dtype=bool)
    choices = []
    for fold in folds:
        test_subjects = fold["test_subjects"]
        if not test_subjects or not set(test_subjects) <= set(subjects.tolist()):
            raise ValueError("Unknown or empty outer-test subjects.")
        rows = np.isin(subjects, test_subjects)
        if assigned[rows].any():
            raise ValueError("Outer-test subjects occur in more than one fold.")
        assigned[rows] = True
        chosen = {}
        for axis, label in enumerate(("h", "v")):
            key = f"fixation_mae_{label}_deg" if criterion == "fixation" else f"rmse_{label}_deg"
            scores = {name: fold["inner_scores"][name][key] for name in names}
            if not all(np.isfinite(s) for s in scores.values()):
                raise ValueError("Inner selection scores must be finite.")
            name = min(names, key=scores.get)
            if predictions[name].shape != (n, 2):
                raise ValueError("Candidate prediction shape differs from the outer-test population.")
            out[rows, axis] = predictions[name][rows, axis]
            chosen[label] = name
        choices.append({"fold": fold["fold"], "test_subjects": test_subjects, "selected": chosen})
    if not assigned.all():
        raise ValueError("Every subject must have exactly one outer-test prediction.")
    return out, choices


def run_one(root: Path, dataset: str, run: str) -> dict:
    source = root / "reports/experiments/nested_cv" / dataset / run / "nested_cv_results.json"
    report = json.loads(source.read_text())
    path = root / "data/processed_nested" / dataset / f"{run}_predictions.npz"
    with np.load(path, allow_pickle=False) as f:
        names = list(f["candidate_names"].tolist())
        if names != report["candidates"]:
            raise ValueError("Candidate order in the report differs from saved predictions.")
        y, subjects, fixation = (f[k] for k in ("y", "subject", "fixation"))
        fixed = {name: f[f"fixed_{i}"] for i, name in enumerate(names)}
        selected, comparisons, choices, references = {}, {}, {}, {}
        pred_to_save = {}
        for criterion in ("fixation", "rmse"):
            pred, choices[criterion] = select_axes(report["folds"], names, fixed, subjects, criterion)
            original = f[f"selected_{criterion}"]
            if not np.array_equal(np.isfinite(pred), np.isfinite(original)):
                raise ValueError("The selected policies must score the same windows.")
            reference = evaluate(y, original, subjects, fixation)
            references[criterion] = reference
            saved = report["nested_selected"][criterion]
            for key in ("fixation_mae_h_deg", "fixation_mae_v_deg", "rmse_h_deg", "rmse_v_deg"):
                if not np.isclose(reference[key], saved[key], rtol=0, atol=1e-9):
                    raise ValueError("The source predictions do not reproduce the source report.")
            selected[criterion] = evaluate(y, pred, subjects, fixation)
            comparisons[criterion] = compare(
                selected[criterion]["fixation_mae_per_subject"],
                reference["fixation_mae_per_subject"], "separate-axis inner selection", "shared inner selection")
            pred_to_save[f"selected_{criterion}"] = pred
    result = {
        "source": str(source.relative_to(root)), "dataset": dataset, "run": run,
        "evidence_status": "exploratory; selection uses inner scores only; datasets already examined",
        "nested_selected": selected, "reference_metrics": references,
        "comparisons": comparisons, "folds": choices,
    }
    directory = root / "reports/experiments/axis_selection" / dataset / run
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "axis_selection.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    cache = root / "data/processed_axis_selection" / dataset
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(cache / f"{run}_predictions.npz", y=y, subject=subjects, fixation=fixation, **pred_to_save)
    print(f"{dataset} {run}: {comparisons['fixation']['reference_mean_deg']} -> "
          f"{comparisons['fixation']['model_mean_deg']}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    results = {d: {run: run_one(root, d, run) for run in RUNS} for d in args.datasets}
    # A common replacement is accepted only when neither axis worsens on any dataset.
    # Do not switch individual datasets after seeing their outer-test scores.
    changes = []
    for dataset in results.values():
        run = dataset["realtime_no_recentre"]
        reference, candidate = run["reference_metrics"]["fixation"], run["nested_selected"]["fixation"]
        changes.append([reference[f"fixation_mae_{a}_deg"] - candidate[f"fixation_mae_{a}_deg"] for a in ("h", "v")])
    values = np.array(changes)
    summary = {
        "plan": "docs/improvement_evaluation.md",
        "evidence_status": "exploratory; no confirmatory superiority claim",
        "decision": {
            "rule": "No axis worsens on any dataset; dataset-balanced mean improvement exceeds 0.01 deg.",
            "all_datasets_evaluated": set(results) == set(DATASETS),
            "adopt_common_policy": bool(set(results) == set(DATASETS)
                                       and np.all(values >= -1e-9) and values.mean() > 0.01),
            "dataset_balanced_mean_improvement_deg": float(values.mean()),
        },
        "results": {d: {run: r["comparisons"] for run, r in runs.items()} for d, runs in results.items()},
    }
    name = "summary.json" if set(results) == set(DATASETS) else "summary_" + "_".join(results) + ".json"
    out = root / "reports/experiments/axis_selection" / name
    out.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary["decision"]), flush=True)


if __name__ == "__main__":
    main()
