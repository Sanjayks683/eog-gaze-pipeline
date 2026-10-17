# Pre-registered plan: the per-subject z-score without re-centring

Written and committed **before** the candidate is run on Datasets 1, 3 or 4 or on the Dataset 3
stress test. It follows the format of `docs/state_space_plan_v2.md`.

## Status of the evidence

- **Dataset 2 is development data, already seen.** The candidate is the control of the gaze-aware
  drift experiment (`scripts/gaze_aware_drift.py --gaze none`, `docs/gaze_aware_drift.md`), found
  and examined there. Dataset 2 cannot confirm it and is never part of the decision.
- **Datasets 1, 3 and 4** have informed earlier pipeline decisions (features, baselines, the nested
  selection), but no run on them has used the candidate. Running them is **prospective validation**,
  not a test on untouched data.
- **The Dataset 3 stress test has never been run**, with or without re-centring.

## The one change

`zscore_per_subject` (`src/preprocessing/normalize.py`) scales every signal channel per subject by a
mean and standard deviation taken from `get_rest_segment` (`src/preprocessing/blink.py`): the 200 ms
before `saccade1_onset`, or the first 10% of the recording when that event is unknown. No recording
in Datasets 1–4 has the event, so every channel's mean and scale come from the first 10% of its
recording (80–120 s).

**Candidate:** `preprocessing.zscore_recentre = False` (`--no-recentre` in `scripts/nested_cv.py` and
`scripts/range_stress_test.py`). Each channel is divided by the same standard deviation, but its mean
is not subtracted, so the signal keeps the zero set by the causal drift baseline.

**Reference:** the switch at its default, the current pipeline.

**Unchanged:** the scale (same segment, so still non-causal: usable only after the first 10%), the
drift baseline, filters, windows and features (the context features' baseline differences are
divided by the same scale), the nested candidates and folds, the XGBoost settings, and the device
(GPU, as every committed nested result).

**Why:** the drift baseline already sets the zero, and the subtracted constants are large and
unrelated to gaze. On Dataset 2 the first 10% of the cleaned signal averages −9.5° (S4, H), +11.5°
(S10, V) and +73.8° (S5, V, a start-up transient). Dropping the mean also removes one non-causal
step; the scale's stays.

Verified before this plan (`tests/test_preprocessing.py`, commit 249f87c):
- the switch keeps the scale and drops the mean;
- it gives the same signal as the drift-free hook with the standard baseline, which is how the
  development control was run;
- at its default it leaves the feature-cache and checkpoint fingerprints unchanged, so existing
  caches and results stay valid.

## Development evidence (Dataset 2; already seen, not counted)

Stress-test protocol (`reports/experiments/gaze_aware/dataset2/gaze_aware_v2_none.json`): XGBoost
with range features, weighted training, 60 s past-only baseline, trained on the other subjects'
full recordings, 5 folds. Fixation MAE H / V, mean over 10 subjects:

| Test recording | Current | No re-centring | Improvement, mean of H and V | Subjects improved |
| :--- | :---: | :---: | :---: | :---: |
| Full | 4.39 / 3.88 | 4.49 / 3.85 | −0.04° | 4 / 10 |
| Right only | 15.53 / 5.68 | 13.31 / 5.43 | +1.24° | 7 / 10 |
| Top only | 7.36 / 9.75 | 7.03 / 6.68 | +1.70° | 7 / 10 |

- **Full recordings:** the H change is S4 (+0.87°); the other nine lie within −0.14 to +0.09°.
- **The stress gain is uneven:** right only, S4 is 7.5° worse in H; top only, 3 subjects are 1.7–2.5°
  worse in V. Two-sided Wilcoxon p (10 subjects): right only H 0.16, top only V 0.027, both
  scenarios' mean of H and V 0.064.
- **For the design:** a significance requirement on Dataset 3's 8 subjects would be underpowered for
  a gain of this size and spread, so the stress criterion below is a size criterion and the tests
  are reported beside it.

## Runs

| Run | Config | Command | Output |
| :--- | :--- | :--- | :--- |
| Dataset 1, nested, real time | `configs/dataset1_range_causal_weighted.yaml` | `scripts/nested_cv.py --track realtime --no-recentre` | `reports/experiments/nested_cv/dataset1/realtime_no_recentre/` |
| Dataset 3, nested, real time | `configs/dataset3_range_head_causal_weighted.yaml` (head pose, as the headline) | same | `.../dataset3/realtime_no_recentre/` |
| Dataset 4, nested, real time | `configs/dataset4_range_causal_weighted.yaml` | same | `.../dataset4/realtime_no_recentre/` |
| Dataset 3 stress test, current | `configs/dataset3_range_causal_weighted.yaml` | `scripts/range_stress_test.py` | `reports/experiments/range_stress_test/dataset3/range_stress_test.json` |
| Dataset 3 stress test, candidate | same | `scripts/range_stress_test.py --no-recentre` | `.../dataset3/range_stress_test_no_recentre.json` |

- **Nested reference:** the committed `reports/experiments/nested_cv/<dataset>/realtime/` results
  (same configs, candidates, folds and device).
- **Stress test:** it has no committed Dataset 3 reference, so both arms run. Its feature sets are
  context and context + range, without head pose (the script has no head-pose set), as on Dataset 2.
  Dataset 3 keeps 25–89 trials per subject in the right-only and top-only recordings (of 200).

**Reference check, run before this plan** (`scripts/recentring_validation.py --check-reference`,
`reports/experiments/recentring/reference_check.json`; it uses only the current pipeline). The
committed Dataset 1 and 3 nested results predate commit 832d9a2, which widened the cache
fingerprint, and Dataset 3's shared `realtime_60s.npz` has since been rewritten by another script's
config, so their caches no longer match by fingerprint. The check therefore does not trust
fingerprints. For each dataset it rebuilds the feature matrix of outer fold 0's selected candidate
with the current code (switch at its default), compares it with the cache the run used, refits that
candidate on outer fold 0 and compares the predictions with the saved ones:

| Dataset | Candidate checked | Rebuilt matrix vs cache | Refit vs saved predictions |
| :--- | :--- | :---: | :---: |
| 1 | 30 s, range, fixation windows | identical | identical (0.0°) |
| 2 | 30 s, range, fixation windows | identical | identical (0.0°) |
| 3 | 30 s, range + head, fixation windows | identical | identical (0.0°) |
| 4 | 30 s, range, fixation windows | identical | identical (0.0°) |

The committed nested results are therefore the reference as they stand; no reference run is
repeated.

## Measures

- **Normal recordings (primary):** per subject, the real-time 5-fold cross-subject fixation MAE of
  the nested-selected model (inner fixation-MAE criterion, `nested_selected.fixation`, the
  headline), H and V separately. Change = candidate − current (positive = worse).
- **Stress test:** per subject, fixation MAE with range features on the right-only and top-only
  recordings, mean of H and V. Improvement = current − candidate (positive = better).

## Decision rule

Adopt the candidate for the real-time track **only if all hold**:

1. **No harm on normal recordings, every confirmatory dataset.** On each of Datasets 1, 3 and 4 and
   on each axis, the mean per-subject change is at most **+0.10°** (the tolerance of the state-space
   plans).
2. **Stress-test improvement, Dataset 3.** In the right-only and in the top-only recordings
   separately, the mean per-subject improvement (mean of H and V) is **more than 0.10°**. A gain within
   the tolerance counts as no change.
3. **Stress-test improvement, Dataset 2.** Met on development data (+1.24° right only, +1.70° top
   only). It is listed so that the rule covers both datasets the stress test supports, but it is not
   re-tested before the decision and cannot confirm.

Dataset 2's normal recordings are not part of the rule.

## Statistics (reported whatever the outcome; not part of the rule)

Through `compare` and `holm` from `scripts/subject_statistics.py`:
- paired by subject: two-sided Wilcoxon signed-rank tests on H, V and their mean; 95% bootstrap CI of
  the mean change (10,000 resamples of subjects, seed 0); subjects improved;
- Holm-Bonferroni over each confirmatory family: **normal recordings** (Datasets 1, 3, 4 × H, V:
  6 tests) and **stress test** (Dataset 3, right only and top only, mean of H and V: 2 tests).
  Dataset 2, when run: raw p-values only.

The rule uses the means, not the tests. No harm is a margin question, which a non-significant test
cannot answer, and with 6 subjects the smallest two-sided Wilcoxon p is 0.031, so Holm over 6 tests
can never reach 0.05 on Dataset 1. The tests set how the result may be described: "significant"
only where the Holm-adjusted p < 0.05.

## Reported whatever the outcome

Per confirmatory dataset: both arms' nested fixation MAE and RMSE, the mean change on each axis with
its CI, subjects improved, every subject's change, the candidates the nested selection chose in each
fold in both arms, and the RMSE-criterion results. Dataset 3 stress test: every scenario (full,
right, top, centre and their random and block controls), both feature sets, per subject.

## If the rule is met

- The real-time track runs with `--no-recentre`. The switch's code default stays on, so every
  earlier result still reproduces.
- **Dataset 2's** nested real-time run and stress test are rerun with the switch off, so that every
  headline row comes from one pipeline. They are development data and not part of the decision, and
  the change to Dataset 2's headline numbers is flagged explicitly here and in the README.
- README and `docs/manuscript_draft.md`: the real-time rows of the results summary and the nested
  sections; the "what real-time means" note and the methods' scaling step (the mean is no longer
  subtracted; the scale still comes from the first 10%); the significance tests
  (`scripts/subject_statistics.py` pointed at the new runs, its Holm family recomputed); the
  stress-test text.
- Not rerun, and labelled as obtained with re-centring: the offline track, the deep models,
  known-start tracking (including the cross-subject estimates its fusion uses), the within-subject
  protocol and the other robustness analyses.

## If it is not met

No number changes. The result is written here, the README's no-re-centring paragraph reports it
with a link, and the manuscript's non-causality limitation notes the test in one clause.

## Stopping rule

This is the one test. If the rule is not met, the re-centring stays and no variants (a causal running
mean, another rest segment, a per-dataset choice) are tried against these scores. Whether the scale
can be estimated causally is a separate question.

## Deviations

None. Run once, analysed once by `scripts/recentring_validation.py`, committed with this plan (its
rule is covered by `tests/test_robustness_scripts.py`).

## Result

`reports/experiments/recentring/validation.json` (analysis), runs in
`reports/experiments/nested_cv/<dataset>/realtime_no_recentre/` and
`reports/experiments/range_stress_test/dataset3/`. Run once on 2026-10-17, as planned; the run itself
changed no existing result.

**Normal recordings (confirmatory).** Nested real-time fixation MAE H / V, mean over subjects:

| Dataset | Current | No re-centring | Change H / V | 95% CI of improvement H; V | Subjects improved H / V | Wilcoxon p H / V (Holm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 (6 subjects) | 1.43 / 1.89 | **1.40 / 1.74** | −0.02 / −0.15 | −0.02 – 0.06; −0.04 – 0.47 | 5 / 3 | 0.22 / 0.84 (1.0 / 1.0) |
| 3 (8) | 3.96 / 3.77 | **3.94 / 3.70** | −0.01 / −0.07 | −0.10 – 0.12; −0.07 – 0.21 | 4 / 6 | 0.84 / 0.38 (1.0 / 1.0) |
| 4 (14) | 0.92 / 1.34 | **0.91 / 1.24** | −0.01 / −0.10 | −0.01 – 0.04; 0.04 – 0.15 | 9 / 11 | 0.54 / 0.004 (1.0 / **0.024**) |

**Dataset 3 stress test (confirmatory).** Range features, fixation MAE H / V:

| Test recording | Current | No re-centring | Improvement, mean of H and V | Subjects improved H / V | Wilcoxon p, mean (Holm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Right only | 12.45 / 5.56 | 9.01 / 5.65 | **+1.68°** | 7 / 2 | 0.039 (0.078) |
| Top only | 6.04 / 7.79 | 5.81 / 6.39 | **+0.81°** | 6 / 7 | 0.15 (0.15) |
| Full recording | 4.42 / 4.46 | 4.23 / 4.51 | +0.08° | 7 / 5 | 0.31 |
| Random trials, right count | 7.53 / 5.25 | 6.40 / 5.55 | +0.41° | 5 / 2 | 0.64 |
| Random trials, top count | 7.18 / 4.94 | 6.43 / 5.22 | +0.23° | 7 / 2 | 0.078 |
| Contiguous block, right count | 6.58 / 4.63 | 5.25 / 4.41 | +0.77° | 7 / 6 | 0.016 |
| Contiguous block, top count | 5.91 / 5.14 | 4.77 / 4.30 | +0.99° | 6 / 7 | 0.078 |

| Criterion | Result | Met |
| :--- | :--- | :---: |
| 1. No harm, Dataset 1 (each axis ≤ +0.10°) | −0.02 / −0.15° | yes |
| 1. No harm, Dataset 3 | −0.01 / −0.07° | yes |
| 1. No harm, Dataset 4 | −0.01 / −0.10° | yes |
| 2. Dataset 3 stress, right only (> 0.10°) | +1.68° | yes |
| 2. Dataset 3 stress, top only (> 0.10°) | +0.81° | yes |
| 3. Dataset 2 stress (development) | +1.24 / +1.70° | met before the plan |

All criteria hold. **Decision: adopt** the z-score without re-centring for the real-time track.

Read with its limits:
- **On normal recordings the change is neutral to slightly better:** every confirmatory dataset's
  mean improves on both axes, by 0.01–0.15°. The only change significant after Holm is an
  improvement, Dataset 4 vertical (−0.10°, 11 of 14 subjects). Dataset 1's vertical gain is S1
  alone (−0.92°); the other five move by −0.12 to +0.09°. The largest single-subject losses are 0.28° (Dataset 3, S4, H) and 0.24°
  (Dataset 3, S6, V).
- **The stress-test gain is real in size but not established by test:** right only +1.68° with 7 of
  8 subjects better horizontally (S2 is 2.4° worse), top only +0.81° with 7 of 8 better vertically.
  After Holm neither p-value is below 0.05, as the plan anticipated for 8 subjects.
- **Part of the gain is not about one-sided gaze.** The candidate also helps the shortened controls
  whose gaze is balanced: +0.77° and +0.99° on contiguous blocks of the same lengths, +0.23–0.41° on
  random trials. On top-only recordings the gain is no larger than on the matching block. A shorter
  recording has a shorter first 10%, so its mean is probably dominated by the drift baseline's
  start-up, which the re-centring then subtracts from the whole recording. The defensible reading
  is that dropping the re-centring removes an arbitrary per-recording offset, most harmful when
  recordings are short or gaze is one-sided, not that it solves one-sided gaze: right-only horizontal error is still
  9.0° against 4.2° on the full recording.
- **All-window RMSE is not part of the rule and moved little, except on Dataset 3:** 3.90 / 3.06 →
  3.92 / 2.94 (Dataset 1), 6.38 / 5.52 → 6.80 / 5.79 (Dataset 3), 2.99 / 3.18 → 2.93 / 3.18
  (Dataset 4). On Dataset 3 the cause is the selection: every fold now picks fixation-only training,
  where the current pipeline picked weighted training in 2 of 5. Over all 36 fixed candidates,
  Dataset 3's RMSE changes by −1.01 to +0.31° (median −0.15 / +0.08°).
- **The weaker candidates gain most.** Over every fixed candidate, fixation MAE falls on median by
  0.09 / 0.28° (Dataset 1), 0.13 / 0.03° (Dataset 3) and 0.06 / 0.11° (Dataset 4), by up to 1.1°,
  and rises by at most 0.18°. Engineered features alone gain most (mean of H and V −0.49, −0.33 and
  −0.27° on Datasets 1, 3 and 4), the context and range candidates −0.04 to −0.18°, presumably
  because context features already absorb part of the offset. The baseline-only reference of the
  significance tests is one of these candidates, so the headline's gain over it shrinks.
- **Nested selection barely moved:** every fold of the candidate picks a 30 s baseline with
  fixation-only training, as the current pipeline did apart from weighted training in 2 of Dataset
  3's folds; Dataset 1 picks context instead of range features in one more fold, Dataset 4 in two.
- **Scope:** the real-time track only. The scale still comes from each recording's first 10%, so
  the z-score is still not causal.

### After adoption, as the plan requires

**Dataset 2 (development, not part of the decision): its headline changes.** Rerun with the switch
off, so that every headline row comes from one pipeline:

| Dataset 2 | Current | No re-centring | Change H / V | Subjects improved H / V | Wilcoxon p H / V |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Nested real-time fixation MAE | 4.49 / 3.81 | **4.31 / 3.75** | −0.18 / −0.06 | 7 / 4 | 0.19 / 0.32 |
| Nested real-time RMSE | 7.49 / 5.75 | 7.29 / 5.73 | −0.20 / −0.02 | – | – |
| Stress test, right only (range) | 15.53 / 5.68 | 13.31 / 5.43 | −2.23 / −0.24 | 7 / 5 | – |
| Stress test, top only (range) | 7.36 / 9.75 | 7.03 / 6.68 | −0.33 / −3.06 | 6 / 7 | – |

- Most of the nested gain is S5 (−1.19° on both axes), whose first 10% held the +73.8° vertical
  start-up transient. S4 gains 0.61° horizontally; S10 loses 0.50°.
- The stress test, run through `scripts/range_stress_test.py --no-recentre`, reproduces the
  development control exactly, as the unit test of the switch implies.
- `validation.json` was regenerated with these runs, which adds its development section; its
  confirmatory part and decision are unchanged.

**The significance tests change** (`scripts/subject_statistics.py`, now reading the adopted run;
the nested-selected model against the 60 s engineered-features-only candidate of the same run).
That candidate gains more from the change than the headline model does, so the headline's margin
over it shrinks:

| Real-time, improvement over engineered features only | Before | After | Holm p before → after |
| :--- | :---: | :---: | :---: |
| Dataset 1 | 1.79 / 1.55 | 1.60 / 1.18 | 0.070 / 0.070 → 0.094 / 0.094 |
| Dataset 2 | 1.17 / 0.76 | 0.85 / 0.48 | **0.039 / 0.012 → 0.012 / 0.012** |
| Dataset 3 | 0.70 / 0.91 | 0.41 / 0.80 | **0.039** / 0.070 → 0.148 / 0.094 |
| Dataset 4 | 0.98 / 0.93 | 0.93 / 0.88 | **0.001 / 0.001 → 0.001 / 0.001** |

**Dataset 3's horizontal gain is no longer significant** (5 of 8 subjects improve, against 8 of 8).
Datasets 2 and 4 stay significant on both axes; Dataset 1 still cannot be with 6 subjects.

**The range features matter less.** In the stress test their gain over context features was largely
the re-centring offset they compensated: on full Dataset 2 recordings it falls from 0.43 / 0.24° to
−0.02 / 0.12°, and on one-sided recordings from 3.75° (right only, H) to −0.01°. In the nested runs
the selection still picks them on Datasets 1, 2 and 3 (3, 5 and 5 of 5 folds, Dataset 3 with head
pose) but in only 1 of 5 Dataset 4 folds, and their margin over context features alone is smaller
(Dataset 2, 60 s, fixation windows: 0.45 / 0.21° → 0.07 / 0.15°).

Also updated: the README and `docs/manuscript_draft.md` (headline rows, the real-time note, the
methods' scaling step, the significance results, the stress-test text), and the per-subject and
nested-candidate figures. Labelled as obtained with re-centring and not rerun: the offline track,
the deep models, known-start tracking, the within-subject protocol, the peripheral-error and
balanced-training analyses, and the CPU comparison tables.
