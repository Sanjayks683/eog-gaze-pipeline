"""Bounded Dataset 2 paper-derived DKF reconstruction check; existing results untouched.

python scripts/published_filter_benchmark.py --workers 4 --xgb-device cuda
See docs/published_filter_benchmark.md: fixed published modal hyperparameters,
shared untrimmed segments, reconstructed calibration, not an exact reproduction.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.known_start_fusion import feature_matrix
from scripts.known_start_paper import FEATURE_BLOCKS, make_anchor_fn
from scripts.subject_statistics import compare, holm
from src.config import CFG, load_config_from_yaml
from src.evaluation.known_start import _choose_level, _fit_estimators, training_pairs
from src.evaluation.known_start_paper import (ONES2, base_estimate, filtered_error,
    fit_components, fit_filter, prepare, segment_arrays)
from src.evaluation.published_battery import Geometry, LID_POINTS_DEG
from src.evaluation.published_calibration import calibrate
from src.evaluation.published_dkf import VERSION, run_segment
from src.features.regression_matrix import load_unified_trials, stack_features

SETTINGS = {"short": {"level": 12, "lambda": [6., 1., 3.]},
            "long": {"level": 10, "lambda": [6., 1., 6.]}}
SOURCES = ("src/evaluation/published_battery.py", "src/evaluation/published_calibration.py",
           "src/evaluation/published_dkf.py", "scripts/published_filter_benchmark.py",
           "src/evaluation/known_start.py", "src/evaluation/known_start_paper.py",
           "scripts/known_start_paper.py", "src/evaluation/state_space.py",
           "configs/dataset2_range_causal_weighted.yaml", "src/features/regression_matrix.py",
           "src/features/context.py", "src/features/engineered.py", "src/preprocessing/filtering.py",
           "src/preprocessing/normalize.py", "src/models/classical_ml.py")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def write_json(path, obj):
    """Generated reports are atomic and strict-finite JSON."""
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as f:
            temp = Path(f.name)
            json.dump(obj, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def segment_manifest(d, length, part):
    segs = [[w] for w in d["short"][part]] if length == "short" else d["long"][part]
    out = []
    for seg in segs:
        idx = np.concatenate([w["scored"] for w in seg])
        if not len(idx):
            raise ValueError("empty scored segment; do not silently change the common manifest")
        out.append({"start": int(seg[0]["start"]), "end": int(idx.max() + 1),
                    "kind": seg[0]["kind"] if length == "short" else "segment",
                    "gaze0": np.asarray(seg[0]["gaze0"]).tolist(), "scored": idx.tolist()})
    return segs, out


def candidate_rows(d):
    """Frozen existing candidate on exactly its original fit/tune/test procedure."""
    out = {}
    for fit_i, test_i in itertools.permutations(range(3), 2):
        tune_i = next(k for k in range(3) if k not in (fit_i, test_i))
        d["levels"] = d["variants"][fit_i]
        for length in ("short", "long"):
            fit_segs, _ = segment_manifest(d, length, fit_i)
            tune_segs, _ = segment_manifest(d, length, tune_i)
            test_segs, manifest = segment_manifest(d, length, test_i)
            windows = [w for seg in fit_segs for w in seg]
            def build():
                fit_segments = [(d, seg, ONES2) for seg in fit_segs]
                return _fit_estimators(training_pairs(d, windows, ONES2), d, fit_segments, None, False), fit_segments
            _choose_level(build, [d], "saccades")
            comps = fit_components(d, d["ranges"][fit_i], windows)
            chosen, rule = comps["chosen"], comps["rule"]
            fn = lambda st, g0, ix: base_estimate(chosen, d, st, g0, ix, True)
            anchor = d["anchor"][fit_i]
            tune = [segment_arrays(d, seg, fn, chosen["bip"]["mv_onset"], anchor) for seg in tune_segs]
            if any(a is None for a in tune):
                raise ValueError("missing tune segment")
            params = fit_filter(tune, d["fs"])
            records = []
            for seg, item in zip(test_segs, manifest):
                arrays = segment_arrays(d, seg, fn, chosen["bip"]["mv_onset"], anchor)
                if arrays is None:
                    raise ValueError("missing candidate test segment")
                idx = np.asarray(item["scored"])
                ref = base_estimate(rule, d, item["start"], item["gaze0"], idx, False)
                records.append({"start": item["start"], "end": item["end"], "kind": item["kind"],
                                "n_scored": len(idx), "scored_sha256": array_digest(idx),
                                "candidate_mae_deg": filtered_error(arrays, params, d["fs"]).tolist(),
                                "reference_mae_deg": np.abs(ref - d["target"][idx]).mean(axis=0).tolist()})
            key = f"fit{fit_i}_tune{tune_i}_test{test_i}_{length}"
            out[key] = {"fit": fit_i, "tune": tune_i, "test": test_i, "length": length,
                        "filter_scales": [float(p.scale) if np.isfinite(p.scale) else "bypass" for p in params],
                        "segments": records}
    return out


def physical_fit(d, geometry, fit_i, length, cache_dir):
    """One fit part / segment length, both held-out test parts. No test-dependent tuning."""
    start = time.time()
    settings = SETTINGS[length]
    lo, hi = d["ranges"][fit_i]
    model = calibrate(d["mono"][:, lo:hi].T, d["target"][lo:hi], d["control"][lo:hi],
                      d["fs"], geometry, settings["level"])
    out = {"calibration": model["log"], "cases": {}}
    for test_i in range(3):
        if test_i == fit_i:
            continue
        tune_i = next(i for i in range(3) if i not in (fit_i, test_i))
        _, manifest = segment_manifest(d, length, test_i)
        records, saved_idx, saved_pred, offsets = [], [], [], [0]
        for item in manifest:
            a, b = item["start"], item["end"]
            z = np.ascontiguousarray(d["mono"][:, a:b].T)
            gaze, labels, stats = run_segment(z, np.deg2rad(np.array(item["gaze0"])), model["electrodes"],
                model["alpha"], model["geometry"], model["q"], model["qb"], model["rb"],
                np.array(settings["lambda"]), d["fs"], np.zeros((len(z), 3)),
                np.zeros((len(z), 3)), np.zeros(len(z)))
            idx = np.asarray(item["scored"], dtype=np.int64)
            pred = np.rad2deg(gaze[idx - a])
            ok = int(stats[3]) == 0 and np.isfinite(pred).all()
            records.append({"start": a, "end": b, "kind": item["kind"], "n_scored": len(idx),
                            "scored_sha256": array_digest(idx), "ok": bool(ok),
                            "mae_deg": np.abs(pred - d["target"][idx]).mean(axis=0).tolist() if ok else None,
                            "diagnostics": {"prunes": int(stats[0]), "numerical_rejects": int(stats[1]),
                                            "blink_replays": int(stats[2]), "failure_code": int(stats[3])}})
            saved_idx.append(idx)
            saved_pred.append(pred)
            offsets.append(offsets[-1] + len(idx))
        key = f"fit{fit_i}_tune{tune_i}_test{test_i}_{length}"
        path = cache_dir / f"{d['subject_id']}_{key}.npz"
        np.savez_compressed(path, sample_index=np.concatenate(saved_idx), predictions=np.vstack(saved_pred),
                            segment_offsets=np.asarray(offsets))
        out["cases"][key] = records
    out["runtime_sec"] = time.time() - start
    print(f"physical {d['subject_id']} fit{fit_i} {length}: {out['runtime_sec']:.1f}s", flush=True)
    return out


def aggregate(subjects):
    per = {length: {name: {} for name in ("candidate", "reference", "physical_dkf")}
           for length in ("short", "long")}
    failures = []
    for subject, result in subjects.items():
        for length in per:
            values = {k: [] for k in per[length]}
            for case, r in result["cases"].items():
                if r["length"] != length:
                    continue
                for row in r["segments"]:
                    values["candidate"].append(row["candidate_mae_deg"])
                    values["reference"].append(row["reference_mae_deg"])
                    if not row["physical"]["ok"]:
                        failures.append({"subject": subject, "case": case, "start": row["start"]})
                    else:
                        values["physical_dkf"].append(row["physical"]["mae_deg"])
            for name in values:
                if name == "physical_dkf" and len(values[name]) != len(values["candidate"]):
                    continue  # failed subject is NOT averaged over its surviving segments
                per[length][name][subject] = np.mean(values[name], axis=0).tolist()
    out = {"per_subject_all_segments": per, "failures": failures, "paired_comparison": {},
           "claim_scope": "Only this paper-derived implementation on shared public-data segments; "
                          "not established superiority over the authors' published DKF."}
    if not failures:
        raw = {}
        for length in per:
            c = compare(per[length]["candidate"], per[length]["physical_dkf"],
                        "frozen own-data fusion", "paper-derived physical DKF reconstruction")
            out["paired_comparison"][length] = c
            for axis in ("h", "v"):
                raw[f"{length}/{axis}"] = c["wilcoxon_p"][axis]
        adjusted = holm(raw)
        for length, c in out["paired_comparison"].items():
            c["wilcoxon_p_holm"] = {axis: adjusted[f"{length}/{axis}"] for axis in ("h", "v")}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--xgb-device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    load_config_from_yaml(str(ROOT / "configs/dataset2_range_causal_weighted.yaml"))
    CFG.cv.xgb_device = args.xgb_device
    outdir = ROOT / "reports/experiments/published_filter_benchmark/dataset2/fixed_modal_v1"
    cache = ROOT / "data/processed_published_filter/dataset2/fixed_modal_v1"
    cache.mkdir(parents=True, exist_ok=True)
    source_hashes = {p: digest(ROOT / p) for p in SOURCES}
    papers = {"battery2019": Path("C:/Users/Slegion/Downloads/EOG-Based_Gaze_Angle_Estimation_Using_a_Battery_Model_of_the_Eye.pdf"),
              "blink2021": Path("C:/Users/Slegion/Downloads/3448018.3457994.pdf"),
              "stationary2023": Path("C:/Users/Slegion/Downloads/1-s2.0-S1746809423007152-main.pdf")}
    paper_hashes = {name: digest(path) if path.is_file() else "not_available_locally" for name, path in papers.items()}
    trials = load_unified_trials()
    matrix = feature_matrix("dataset2", trials)
    X, y, fix = stack_features(matrix, FEATURE_BLOCKS), matrix["y"].astype(np.float64), matrix["fixation"]
    results = {}
    log = []
    anchor_fn = make_anchor_fn(matrix, X, y, fix, log)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for trial in trials:
            path = outdir / f"{trial.subject_id}.json"
            rawdir = Path(CFG.paths.dataset2_dir) / trial.subject_id
            raw_hashes = {f.name: digest(f) for f in sorted(rawdir.glob("*.mat"))}
            provenance = {"version": VERSION, "source_sha256": source_hashes,
                          "raw_sha256": raw_hashes, "paper_sha256": paper_hashes,
                          "settings": SETTINGS, "xgb_device": args.xgb_device}
            if path.exists():
                if not args.resume:
                    raise FileExistsError(f"{path} exists; use --resume for verified reuse")
                previous = json.loads(path.read_text(encoding="utf-8"))
                if previous["provenance"] != provenance:
                    raise ValueError(f"stale source/data/settings for {path}; use a new experiment path")
                results[trial.subject_id] = previous
                print(f"Verified reuse: {trial.subject_id}", flush=True)
                continue
            print(f"Preparing shared protocol and GPU anchors: {trial.subject_id}", flush=True)
            d = prepare(trial, anchor_fn)
            geometry = Geometry(float(loadmat(rawdir / "PD.mat")["PD"].item()),
                                float(loadmat(rawdir / "Dist_screen.mat")["Dist_screen"].item()))
            futures = {(i, length): pool.submit(physical_fit, d, geometry, i, length, cache)
                       for i in range(3) for length in ("short", "long")}
            cases = candidate_rows(d)
            calibration = {}
            for (i, length), future in futures.items():
                physical = future.result()
                calibration[f"fit{i}_{length}"] = physical["calibration"]
                for key, records in physical["cases"].items():
                    ours = cases[key]["segments"]
                    if len(ours) != len(records):
                        raise ValueError("mismatched segment count")
                    for r, p in zip(ours, records):
                        if any(r[k] != p[k] for k in ("start", "end", "kind", "n_scored", "scored_sha256")):
                            raise ValueError("mismatched segment manifest")
                        r["physical"] = p
            result = {"subject": trial.subject_id, "provenance": provenance, "calibration": calibration,
                      "cases": cases, "scope": "approximate reconstruction, fixed published modal settings"}
            write_json(path, result)
            results[trial.subject_id] = result
            partial = aggregate(results)
            print(f"Completed {len(results)}/{len(trials)} subjects; failed segments {len(partial['failures'])}", flush=True)
    out = aggregate(results)
    expected = json.loads((ROOT / "reports/experiments/known_start_paper/dataset2/known_start_paper.json").read_text())
    checks = {}
    for length in ("short", "long"):
        for method, key in (("candidate", "candidate"), ("reference", "ref")):
            actual = out["per_subject_all_segments"][length][method]
            old = expected["same_subject"][f"{length}_{key}"]["per_subject_deg"]
            deviation = max(abs(actual[s][axis] - old[s]["all"][axis]) for s in actual for axis in (0, 1))
            checks[f"{length}_{method}"] = {"max_abs_subject_difference_deg": deviation,
                                           "within_saved_rounding": bool(deviation <= .00015)}
    out.update({"dataset": "dataset2", "version": VERSION, "settings": SETTINGS,
                "source_sha256": source_hashes, "candidate_reproduction": checks,
                "lid_points_deg": LID_POINTS_DEG.tolist(), "anchor_log": log,
                "runtime_sec": time.time() - t0, "status": "completed_reconstruction_check",
                "exact_replication": False, "dataset3_status": "missing same-session stationary calibration"})
    if not all(c["within_saved_rounding"] for c in checks.values()):
        out["status"] = "candidate_reproduction_mismatch_requires_review"
    write_json(outdir / "results.json", out)
    print(json.dumps({"status": out["status"], "failures": len(out["failures"]),
                      "candidate_reproduction": checks, "runtime_sec": out["runtime_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
