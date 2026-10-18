"""Independently recompute the physical benchmark's saved segment errors.

Read-only with respect to all models, predictions and original result files.
Writes only its own audit.json after checking every completed subject and the
frozen source commit. Can also check an in-progress prefix with --partial.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config_from_yaml
from src.features.regression_matrix import load_unified_trials
from scripts.published_filter_benchmark import array_digest, write_json


def cohort_review(results):
    """Never mistake the mean of only failure-free subjects for a full-cohort score."""
    out = {"exact_published_replication": False,
           "superiority_over_original_paper_established": False,
           "decision": "retain as exploratory reconstruction; do not replace current method or claim an exact published benchmark",
           "dataset3": "not run: missing same-session stationary calibration recordings/electrode parameters",
           "lengths": {}}
    for length, methods in results['per_subject_all_segments'].items():
        n = len(methods['candidate'])
        failures = sum(r['case'].endswith(length) for r in results['failures'])
        summaries = {}
        for name, scores in methods.items():
            summaries[name] = {"n_complete_subjects": len(scores), "n_expected_subjects": n,
                               "full_cohort_mean_mae_deg": np.array(list(scores.values())).mean(axis=0).tolist()
                               if len(scores) == n else None}
        out['lengths'][length] = {"failed_physical_evaluations": failures, "methods": summaries,
                                 "paired_inference": "not used for superiority claims; reconstruction/calibration/search differ from the paper"}
    return out


def audit_subject(result, target, cache):
    errors, failed, segments = 0., 0, 0
    prediction_hashes = {}
    for case, data in result["cases"].items():
        path = cache / f"{result['subject']}_{case}.npz"
        prediction_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as saved:
            indices, predictions, offsets = saved["sample_index"], saved["predictions"], saved["segment_offsets"]
        if len(offsets) != len(data["segments"]) + 1 or offsets[0] != 0 or offsets[-1] != len(indices):
            raise ValueError(f"bad segment offsets: {path}")
        if predictions.shape != (len(indices), 2) or np.any(np.diff(offsets) <= 0):
            raise ValueError(f"bad saved prediction shape: {path}")
        for j, row in enumerate(data["segments"]):
            lo, hi = offsets[j:j + 2]
            idx, pred = indices[lo:hi], predictions[lo:hi]
            if len(idx) != row["n_scored"] or array_digest(idx) != row["scored_sha256"]:
                raise ValueError(f"scoring index mismatch: {path}, segment {j}")
            if np.any(np.diff(idx) <= 0) or idx[0] < row["start"] or idx[-1] >= row["end"]:
                raise ValueError(f"scored indices outside segment: {path}")
            physical = row["physical"]
            if physical["ok"]:
                if not np.isfinite(pred).all() or physical["diagnostics"]["failure_code"] != 0:
                    raise ValueError(f"finite-success mismatch: {path}")
                mae = np.abs(pred - target[idx]).mean(axis=0)
                deviation = float(np.max(np.abs(mae - physical["mae_deg"])))
                errors = max(errors, deviation)
                if deviation > 1e-10:
                    raise ValueError(f"segment error does not reproduce: {path}: {deviation}")
            else:
                failed += 1
                if physical["mae_deg"] is not None:
                    raise ValueError("a failed segment must not have a surviving-samples error mean")
            segments += 1
    return {"segments_checked": segments, "failed_segments_retained": failed,
            "max_segment_mae_difference_deg": errors, "prediction_sha256": prediction_hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--source-commit", default="b24156c")
    args = parser.parse_args()
    folder = ROOT / "reports/experiments/published_filter_benchmark/dataset2/fixed_modal_v1"
    cache = ROOT / "data/processed_published_filter/dataset2/fixed_modal_v1"
    load_config_from_yaml(str(ROOT / "configs/dataset2_range_causal_weighted.yaml"))
    trials = {t.subject_id: t for t in load_unified_trials()}
    paths = sorted(folder.glob("S*.json"))
    if not paths or (not args.partial and {p.stem for p in paths} != set(trials)):
        raise ValueError("full audit requires every subject; --partial is for progress checks")
    subjects = {}
    for path in paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        for relative, expected in result["provenance"]["source_sha256"].items():
            content = subprocess.run(["git", "show", f"{args.source_commit}:{relative}"], cwd=ROOT,
                                     capture_output=True, check=True).stdout
            # Git stores LF, while Windows checkouts may have CRLF. Accept only
            # those exact byte representations of the same frozen source blob.
            lf = content.replace(b"\r\n", b"\n")
            hashes = {hashlib.sha256(v).hexdigest() for v in (content, lf, lf.replace(b"\n", b"\r\n"))}
            if expected not in hashes:
                raise ValueError(f"frozen source hash mismatch for {relative}")
        subjects[result["subject"]] = audit_subject(result, trials[result["subject"]].target_angle, cache)
    out = {"status": "partial_audit_passed" if args.partial else "full_audit_passed",
           "frozen_source_commit": args.source_commit, "subjects": subjects,
           "segments_checked": sum(v["segments_checked"] for v in subjects.values()),
           "failed_segments_retained": sum(v["failed_segments_retained"] for v in subjects.values()),
           "max_segment_mae_difference_deg": max(v["max_segment_mae_difference_deg"] for v in subjects.values())}
    packages = ("numpy", "scipy", "xgboost", "scikit-learn", "numba", "llvmlite", "PyWavelets")
    out["environment"] = {"python": sys.version, "packages": {name: importlib.metadata.version(name) for name in packages}}
    write_json((cache / "audit_partial.json") if args.partial else (folder / "audit.json"), out)
    if not args.partial:
        completed = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        write_json(folder / "review.json", cohort_review(completed))
    print(json.dumps({k: v for k, v in out.items() if k != "subjects"}, indent=2))


if __name__ == "__main__":
    main()
