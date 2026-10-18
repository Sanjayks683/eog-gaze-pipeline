"""
src/evaluation/known_start_paper.py
===================================
The closer, approximate within-subject known-start comparison with Barbara et al., as planned in
docs/known_start_paper_plan.md: same subject only, every estimator fitted on the test subject's own
data, and the recording's three parts used as fit / tune / test in all six orderings, as the paper
does. The protocol's labels, windows, subsets and scoring are those of src/evaluation/known_start.py,
unchanged.

What differs from that module:

  * Fair detection. The eye-movement detector's velocity scale and the blink rule's displacement
    scale come from the fit part only (detect_eye_movements(scale_range=...)), not the whole
    recording.
  * Three candidate components, each fitted on the fit part:
      blinks      a logistic-regression blink classifier over detected events, trained on blink
                  labels computed from the fit part alone; it replaces the blink rule only when
                  its cross-validated disagreement with those labels is lower than the rule's
      electrodes  each displacement measured on the four monopolar electrodes (up, down, right,
                  left) and mapped to gaze by a 2 x 4 least-squares map, used per axis only when
                  its leave-one-out error on the fit part beats the bipolar 2 x 2 map
      anchor      an absolute gaze estimate from a model trained on the fit part only (supplied
                  by the caller), fused with the saccade sum by the state-space filter of
                  src/evaluation/state_space.py; its noise parameters and scale (including the
                  bypass) are fitted on the tune part, where the anchor is out of sample
  * Estimators: ref (the detected-saccade estimator, with the head-rotation term where the
    recording has head pose), blinks, electrodes, both (blinks + electrodes), anchor (ref +
    anchor) and candidate (both + anchor).
  * Outliers: Tukey's far-out fence per subject and window kind as before, and also the paper's
    excluded share: per subject and kind, the worst segments by the mean of H and V error.
"""

from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal

from src.config import CFG
from src.data.schema import Trial
from src.data.unify import MONOPOLAR_MAPS
from src.evaluation.known_start import (BLINK, PAPER_KNOWN_START, _choose_level, _fit_estimators,
                                        _fit_no_intercept, _level_candidates, _movements_at_level, _ms,
                                        _outliers, _saccade_displacement, _summary, _vor_displacement,
                                        ground_truth_labels, prepare_recording, training_pairs)
from src.evaluation.state_space import LAG_SEC, AxisParams, filter_axis, fit_axis_params, select_scales

ESTIMATORS = ("ref", "blinks", "electrodes", "both", "anchor", "candidate")
ANCHORED = ("anchor", "candidate")
MONO_ROLES = ("up_key", "down_key", "right_key", "left_key")
MIN_EVENTS_PER_CLASS = 5   # labelled blink and non-blink events needed to train the classifier
CV_FOLDS = 5
ONES2 = np.ones(2)


# ---------------------------------------------------------------------------
# Signals, parts and measurements
# ---------------------------------------------------------------------------

def monopolar_signals(trial: Trial, n: int) -> Optional[np.ndarray]:
    """(4, n) up, down, right and left electrodes, low-passed like H and V; None without them."""
    mapping = MONOPOLAR_MAPS.get(trial.dataset_source)
    if mapping is None:
        return None
    keys = [mapping.get(role) for role in MONO_ROLES]
    if any(k is None or k not in trial.channels for k in keys):
        return None
    b, a = sp_signal.butter(4, CFG.known_start.lowpass_hz / (0.5 * trial.fs))
    return np.stack([sp_signal.filtfilt(b, a, np.asarray(trial.channels[k], dtype=np.float64))[:n] for k in keys])


def part_ranges(d: Dict) -> List[Tuple[int, int]]:
    """Sample range of each protocol part: its first window's start to its last window's end."""
    trials = sorted({w["trial"] for w in d["windows"]})
    out = []
    for part in np.array_split(np.array(trials), CFG.known_start.n_subsets):
        members = set(part.tolist())
        ws = [w for w in d["windows"] if w["trial"] in members]
        out.append((int(min(w["start"] for w in ws)), int(max(w["end"] for w in ws))))
    return out


def event_levels(signal: np.ndarray, onset: np.ndarray, offset: np.ndarray, level_win: int,
                 gap: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    (before, delta), each (n_events, n_channels): the median level before each event and the
    median level after it minus that, measured exactly as detect_eye_movements measures H and V.
    """
    n, k = signal.shape[1], len(onset)
    before = np.zeros((k, signal.shape[0]))
    delta = np.zeros((k, signal.shape[0]))
    for i, (s, e) in enumerate(zip(onset, offset)):
        lo = max(s - level_win, offset[i - 1] if i else 0, 0)
        hi = min(e + gap + level_win, onset[i + 1] if i + 1 < k else n, n)
        before[i] = np.median(signal[:, lo:s] if s > lo else signal[:, max(s - 1, 0):s + 1], axis=1)
        a0 = min(e + gap, hi - 1)
        delta[i] = np.median(signal[:, a0:hi], axis=1) - before[i]
    return before, delta


def peak_deviation(signal: np.ndarray, onset: np.ndarray, offset: np.ndarray, before: np.ndarray,
                   gap: int) -> np.ndarray:
    """(n_events, n_channels) signed largest deviation from the level before, over each event and its gap."""
    n = signal.shape[1]
    out = np.zeros((len(onset), signal.shape[0]))
    for i, (s, e) in enumerate(zip(onset, offset)):
        seg = signal[:, s:max(min(e + gap, n), s + 1)] - before[i][:, None]
        out[i] = seg[np.arange(seg.shape[0]), np.argmax(np.abs(seg), axis=1)]
    return out


# ---------------------------------------------------------------------------
# Blink classifier
# ---------------------------------------------------------------------------

def blink_features(events: Dict, fs: float, mono_peak: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Per detected event: log duration, log vertical excursion, log |net V| and |net H| change, the
    share of the excursion that came back, how well it cancels a neighbouring event's vertical
    change (the blink-pair rule's quantity) and, with electrodes, the up/down asymmetry of its
    peak deviations (an eyelid moves the upper electrode far more than the lower one, while an
    eye rotation moves them in opposite directions).
    """
    eps = 1e-9
    duration = (events["offset"] - events["onset"]) / fs
    dv, dh, exc = events["delta"][:, 1], events["delta"][:, 0], events["excursion_v"]
    pair = np.ones(len(dv))
    pair_gap = _ms(CFG.known_start.blink_pair_ms, fs)
    for i in range(len(dv) - 1):
        if events["onset"][i + 1] - events["offset"][i] < pair_gap and dv[i] * dv[i + 1] < 0:
            c = abs(dv[i] + dv[i + 1]) / (max(abs(dv[i]), abs(dv[i + 1])) + eps)
            pair[i], pair[i + 1] = min(pair[i], c), min(pair[i + 1], c)
    cols = [np.log(duration + 1e-3), np.log(exc + eps), np.log(np.abs(dv) + eps), np.log(np.abs(dh) + eps),
            (exc - np.abs(dv)) / (exc + eps), pair]
    if mono_peak is not None:
        up, down = mono_peak[:, 0], mono_peak[:, 1]
        total = np.abs(up) + np.abs(down) + eps
        cols += [(np.abs(up) - np.abs(down)) / total, (up + down) / total]
    return np.column_stack(cols)


def classifier_choice(features: np.ndarray, labels: np.ndarray, rule: np.ndarray) -> Tuple[Optional[object], Dict]:
    """
    A fitted classifier when its cross-validated disagreement with the labels is lower than the
    rule's, else None. All three arrays cover the fit part's events only.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels, rule = np.asarray(labels, bool), np.asarray(rule, bool)
    rule_disagreements = int((rule != labels).sum())
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if min(positives, negatives) < MIN_EVENTS_PER_CLASS:
        return None, {"choice": "rule", "reason": "too few labelled events", "rule_disagreements": rule_disagreements}
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    folds = StratifiedKFold(min(CV_FOLDS, positives, negatives), shuffle=True, random_state=0)
    cv_disagreements = int((cross_val_predict(model, features, labels, cv=folds) != labels).sum())
    log = {"rule_disagreements": rule_disagreements, "classifier_cv_disagreements": cv_disagreements,
           "fit_events": len(labels), "fit_blinks": positives}
    if cv_disagreements >= rule_disagreements:
        return None, {"choice": "rule", **log}
    return model.fit(features, labels), {"choice": "classifier", **log}


def choose_blinks(d: Dict, fit_range: Tuple[int, int], mono_peak: Optional[np.ndarray]) -> Tuple[np.ndarray, Dict]:
    """
    Blink decision per detected event (d's active events). The classifier is trained on the fit
    part's events, labelled by blink labels computed from the fit part's signal alone, so no
    statistic of the other parts reaches it.
    """
    events, (lo, hi) = d["events"], fit_range
    rule = events["is_blink"]
    if len(events["onset"]) == 0:
        return rule, {"choice": "rule", "reason": "no events"}
    cache = d.setdefault("fit_part_blinks", {})
    if fit_range not in cache:   # the labels depend on the part only, not on the level window
        cache[fit_range] = ground_truth_labels(d["hv"][:, lo:hi], d["fs"], d["control"][lo:hi]) == BLINK
    blink = cache[fit_range]
    in_fit = (events["onset"] >= lo) & (events["offset"] <= hi)
    labels = np.array([blink[s - lo:e - lo].any() for s, e in zip(events["onset"][in_fit], events["offset"][in_fit])],
                      dtype=bool)
    features = blink_features(events, d["fs"], mono_peak)
    model, log = classifier_choice(features[in_fit], labels, rule[in_fit])
    if model is None:
        return rule, log
    return model.predict(features).astype(bool), log


# ---------------------------------------------------------------------------
# Displacement maps and estimates
# ---------------------------------------------------------------------------

def fit_map(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """A (2 x p) without intercept (predictions X @ A.T) and the mean leave-one-out |error| per axis."""
    A = _fit_no_intercept(X, Y)
    hat = np.einsum("ij,jk,ik->i", X, np.linalg.pinv(X.T @ X), X)
    loo = (Y - X @ A.T) / np.clip(1.0 - hat, 1e-6, None)[:, None]
    return A, np.abs(loo).mean(axis=0)


def movement_view(d: Dict, keep: np.ndarray, signal: Optional[np.ndarray] = None,
                  before: Optional[np.ndarray] = None, delta: Optional[np.ndarray] = None) -> Dict:
    """d with its kept movements replaced (and, for the electrodes, its signal and levels)."""
    events = d["events"]
    view = dict(d)
    view.update(hv=d["hv"] if signal is None else signal,
                mv_onset=events["onset"][keep],
                mv_before=(events["before"] if before is None else before)[keep],
                mv_delta=(events["delta"] if delta is None else delta)[keep],
                mv_known=events["offset"][keep] + _ms(CFG.known_start.after_gap_ms, d["fs"]) + d["level_win"])
    return view


def fit_components(d: Dict, fit_range: Tuple[int, int], fit_windows: List[Dict]) -> Dict:
    """
    For the rule's and the chosen blink decisions: the bipolar map, and with electrodes the 2 x 4
    map and the per-axis choice between them, all fitted on the fit part's saccade windows.
    """
    events = d["events"]
    gap = _ms(CFG.known_start.after_gap_ms, d["fs"])
    mono = d.get("mono")
    mono_before = mono_delta = mono_peak = None
    if mono is not None and len(events["onset"]):
        mono_before, mono_delta = event_levels(mono, events["onset"], events["offset"], d["level_win"], gap)
        mono_peak = peak_deviation(mono, events["onset"], events["offset"], mono_before, gap)
    chosen, blink_log = choose_blinks(d, fit_range, mono_peak)
    out = {"blink_log": blink_log}
    for kind, is_blink in (("rule", events["is_blink"]), ("chosen", chosen)):
        keep = ~np.asarray(is_blink, bool)
        bip = movement_view(d, keep)
        X, Y = training_pairs(bip, fit_windows, ONES2)["saccades"]
        A_bip, loo_bip = fit_map(X, Y)
        entry = {"bip": bip, "A_bip": A_bip, "mono": None, "A_mono": None, "use_mono": np.zeros(2, bool)}
        if mono_before is not None:
            view = movement_view(d, keep, mono, mono_before, mono_delta)
            Xm, Ym = training_pairs(view, fit_windows, np.ones(mono.shape[0]))["saccades"]
            if len(Xm) > Xm.shape[1]:
                A_mono, loo_mono = fit_map(Xm, Ym)
                entry.update(mono=view, A_mono=A_mono, use_mono=loo_mono < loo_bip)
        out[kind] = entry
    return out


def base_estimate(entry: Dict, d: Dict, start: int, gaze0: np.ndarray, idx: np.ndarray, electrodes: bool) -> np.ndarray:
    """(len(idx), 2) known-start estimate from summed displacements (plus the head term where there is one)."""
    pred = _saccade_displacement(entry["bip"], start, idx) @ entry["A_bip"].T
    if electrodes and entry["mono"] is not None and entry["use_mono"].any():
        mono = _saccade_displacement(entry["mono"], start, idx) @ entry["A_mono"].T
        pred = np.where(entry["use_mono"][None, :], mono, pred)
    pred = gaze0 + pred
    if d.get("vor") is not None:
        pred = pred + _vor_displacement(d, start, idx)
    return pred


# ---------------------------------------------------------------------------
# State-space fusion with an anchor fitted on the tune part
# ---------------------------------------------------------------------------

def segment_arrays(d: Dict, windows: List[Dict], base_fn: Callable, onsets_all: np.ndarray,
                   anchor: np.ndarray) -> Optional[Dict]:
    """One known-start segment's arrays for the filter: s (base over the span), x (anchor), onsets, at, target."""
    start, gaze0 = windows[0]["start"], windows[0]["gaze0"]
    idx = np.concatenate([w["scored"] for w in windows])
    if len(idx) == 0:
        return None
    span = np.arange(start, idx.max() + 1)
    onsets = onsets_all[(onsets_all >= start) & (onsets_all <= span[-1])] - start
    return {"start": int(start), "s": base_fn(start, gaze0, span), "x": anchor[span], "onsets": onsets,
            "at": idx - start, "target": d["target"][idx], "target_span": d["target"][span]}


def fit_filter(segments: List[Dict], fs: float) -> Tuple[AxisParams, AxisParams]:
    """
    Per-axis filter parameters and noise scale from the given (tune-part) segments, exactly as
    known_start._fit_kalman derives them from fit segments.
    """
    lag = int(round(LAG_SEC * fs))
    collected = {a: {"abs": [], "pairs": [], "err": [], "moves": [], "secs": []} for a in (0, 1)}
    for seg in segments:
        at, s, x, target = seg["at"], seg["s"], seg["x"], seg["target"]
        scored = set(at.tolist())
        partner = np.array([i for i in at if i + lag in scored], dtype=int)
        onsets = np.sort(seg["onsets"])
        for a in (0, 1):
            residual = x[at, a] - target[:, a]
            collected[a]["abs"].append(residual[np.isfinite(residual)])
            if len(partner):
                pair = np.column_stack([x[partner, a] - seg["target_span"][partner, a],
                                        x[partner + lag, a] - seg["target_span"][partner + lag, a]])
                collected[a]["pairs"].append(pair[np.isfinite(pair).all(axis=1)])
            collected[a]["err"].append(s[at, a] - target[:, a])
            collected[a]["moves"].append(np.searchsorted(onsets, at, side="right"))
            collected[a]["secs"].append(at / fs)
    params = []
    for a in (0, 1):
        c = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in collected[a].items() if k != "pairs"}
        pairs = np.vstack(collected[a]["pairs"]) if collected[a]["pairs"] else np.zeros((0, 2))
        params.append(fit_axis_params(c["abs"], pairs, c["err"], c["moves"], c["secs"]))
    return select_scales(tuple(params), segments, fs)


def filtered_error(seg: Dict, params: Tuple[AxisParams, AxisParams], fs: float) -> np.ndarray:
    pred = np.column_stack([filter_axis(seg["s"][:, a], seg["x"][:, a], seg["onsets"], fs, params[a]) for a in (0, 1)])
    return np.abs(pred[seg["at"]] - seg["target"]).mean(axis=0)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

def paper_excluded_share(dataset: str, length: str) -> Optional[float]:
    """The paper's excluded share of segments for this dataset and segment length, if it reports one."""
    rows = [r for r in PAPER_KNOWN_START.get(dataset, []) if r[1].startswith(length)]
    return rows[0][4] if rows else None


def trimmed_summaries(per_subject: List[list], share: Optional[float]) -> Dict[str, float]:
    """Per window kind with Tukey's fence, and over all segments with the paper's excluded share."""
    by_kind, paper = {"saccade": [], "blink": []}, []
    for segments in per_subject:
        if not segments:
            continue
        errs = np.array([e for e, _ in segments])
        kinds = np.array([k for _, k in segments])
        flags = np.zeros(len(errs), dtype=bool)
        drop = np.zeros(len(errs), dtype=bool)
        for kind in np.unique(kinds):
            where = np.flatnonzero(kinds == kind)
            flags[where] = _outliers(errs[where])
            m = int(round(share * len(where))) if share else 0
            if m:
                drop[where[np.argsort(errs[where].mean(axis=1))[::-1][:m]]] = True
        for kind, values in by_kind.items():
            keep = (kinds == kind) & ~flags
            if keep.any():
                values.append(errs[keep].mean(axis=0))
        if share:
            paper.append(errs[~drop].mean(axis=0))
    out = {}
    for kind, values in by_kind.items():
        if values:
            v = np.array(values)
            out[f"{kind}_windows_trimmed_mae_h_deg"] = float(v[:, 0].mean())
            out[f"{kind}_windows_trimmed_mae_v_deg"] = float(v[:, 1].mean())
    if paper:
        p = np.array(paper)
        out.update({"paper_share": share, "paper_share_mae_h_deg": float(p[:, 0].mean()),
                    "paper_share_mae_v_deg": float(p[:, 1].mean()),
                    "paper_share_mae_h_sd_deg": float(p[:, 0].std()), "paper_share_mae_v_sd_deg": float(p[:, 1].std())})
    return out


def prepare(trial: Trial, anchor_fn: Optional[Callable] = None) -> Dict:
    """known_start.prepare_recording plus the electrodes, part ranges, per-part detections and anchors."""
    d = prepare_recording(trial)
    n = len(d["target"])
    d["control"] = np.asarray(trial.channels["ControlSignal"])[:n]
    d["mono"] = monopolar_signals(trial, n)
    d["ranges"] = part_ranges(d)
    d["variants"] = [{lw: _movements_at_level(trial, d["hv"], d["fs"], n, lw, scale_range=r)
                      for lw in _level_candidates()} for r in d["ranges"]]
    d["anchor"] = None if anchor_fn is None else np.asarray(anchor_fn(trial, d), dtype=np.float64)
    return d


def run_paper_protocol(trials: List[Trial], anchor_fn: Optional[Callable] = None,
                       fit_filter_fn: Callable = fit_filter) -> Dict:
    """
    Same-subject known-start evaluation under the paper's rules. `anchor_fn(trial, d)` returns
    (n_subsets, n_samples, 2): for each part k, causal absolute gaze estimates from a model trained
    on part k only (NaN where none exists yet). Without it the anchored estimators are skipped.
    """
    cfg = CFG.known_start
    data = [prepare(t, anchor_fn) for t in trials
            if t.target_angle is not None and "ControlSignal" in t.channels and t.has_bipolar()]
    if not data:
        raise ValueError("The known-start protocol needs trials with target_angle, ControlSignal, H and V.")
    anchored = all(d["anchor"] is not None for d in data)
    estimators = ESTIMATORS if anchored else tuple(e for e in ESTIMATORS if e not in ANCHORED)
    keys = [f"{length}_{est}" for length in ("short", "long") for est in estimators]
    subjects = sorted({d["subject_id"] for d in data})
    per_subject = {k: [] for k in keys}
    logs = {"level_window_ms": [], "blinks": [], "electrodes_axes": [], "filter_scales": {e: [] for e in ANCHORED}}

    for s in subjects:
        acc = {k: [] for k in keys}
        for d in (d for d in data if d["subject_id"] == s):
            selector = "saccades_vor" if d["vor"] is not None else "saccades"
            for fit_i, test_i in itertools.permutations(range(cfg.n_subsets), 2):
                tune_i = next(k for k in range(cfg.n_subsets) if k not in (fit_i, test_i))
                d["levels"] = d["variants"][fit_i]   # detection scaled on the fit part only
                for length in ("short", "long"):
                    if length == "short":
                        fit_windows = d["short"][fit_i]
                        fit_segs = [[w] for w in fit_windows]
                        tune_segs, test_segs = [[w] for w in d["short"][tune_i]], [[w] for w in d["short"][test_i]]
                    else:
                        fit_segs = d["long"][fit_i]
                        fit_windows = [w for seg in fit_segs for w in seg]
                        tune_segs, test_segs = d["long"][tune_i], d["long"][test_i]

                    def build(rec=d, windows=fit_windows, segs=fit_segs):
                        fit_segments = [(rec, seg, ONES2) for seg in segs]
                        return _fit_estimators(training_pairs(rec, windows, ONES2), rec, fit_segments, None, False), fit_segments

                    logs["level_window_ms"].append(_choose_level(build, [d], selector))
                    comps = fit_components(d, d["ranges"][fit_i], fit_windows)
                    logs["blinks"].append(comps["blink_log"]["choice"])
                    logs["electrodes_axes"].append(comps["chosen"]["use_mono"].tolist())
                    bases = {"ref": (comps["rule"], False), "blinks": (comps["chosen"], False),
                             "electrodes": (comps["rule"], True), "both": (comps["chosen"], True)}
                    for est, (entry, electrodes) in bases.items():
                        for seg in test_segs:
                            idx = np.concatenate([w["scored"] for w in seg])
                            if len(idx) == 0:
                                continue
                            pred = base_estimate(entry, d, seg[0]["start"], seg[0]["gaze0"], idx, electrodes)
                            kind = seg[0]["kind"] if length == "short" else "segment"
                            acc[f"{length}_{est}"].append((np.abs(pred - d["target"][idx]).mean(axis=0), kind))
                    if not anchored:
                        continue
                    anchor = d["anchor"][fit_i]   # trained on the fit part; out of sample on tune and test
                    for est, base_name in (("anchor", "ref"), ("candidate", "both")):
                        entry, electrodes = bases[base_name]
                        fn = lambda st, g0, ix, e=entry, el=electrodes: base_estimate(e, d, st, g0, ix, el)
                        onsets_all = entry["bip"]["mv_onset"]
                        tune = [a for a in (segment_arrays(d, seg, fn, onsets_all, anchor) for seg in tune_segs) if a]
                        params = fit_filter_fn(tune, d["fs"])
                        logs["filter_scales"][est].append([params[0].scale, params[1].scale])
                        for seg in test_segs:
                            arrays = segment_arrays(d, seg, fn, onsets_all, anchor)
                            if arrays is None:
                                continue
                            kind = seg[0]["kind"] if length == "short" else "segment"
                            acc[f"{length}_{est}"].append((filtered_error(arrays, params, d["fs"]), kind))
        for k in keys:
            per_subject[k].append(acc[k])

    datasets = sorted({t.dataset_source for t in trials})
    dataset = datasets[0] if len(datasets) == 1 else None
    same = {}
    for k in keys:
        length = k.split("_", 1)[0]
        same[k] = {**_summary(per_subject[k], subjects),
                   **trimmed_summaries(per_subject[k], paper_excluded_share(dataset, length) if dataset else None)}
    count = lambda values: {v: sum(1 for x in values if str(x) == v) for v in sorted(set(map(str, values)))}
    return {
        "protocol": "known start under the paper's rules (docs/known_start_paper_plan.md): same subject, "
                    "fit / tune / test parts in all six orderings, detector scales from the fit part",
        "datasets": datasets, "subjects": subjects, "estimators": list(estimators),
        "config": dict(vars(cfg)),
        "same_subject": same,
        "choices": {"level_window_ms": count(logs["level_window_ms"]), "blinks": count(logs["blinks"]),
                    "electrodes_used_h_v": count([tuple(v) for v in logs["electrodes_axes"]]),
                    "filter_scales_h_v": {e: count([tuple(v) for v in vals]) for e, vals in logs["filter_scales"].items()}},
    }
