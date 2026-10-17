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

To be written after the run.
