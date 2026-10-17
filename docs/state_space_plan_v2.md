# Pre-registered plan, revision 2: state-space fusion with a bypass

Written and committed **before** the revised filter is run on any dataset. It follows
`docs/state_space_plan.md`, whose run on Dataset 2 improved long segments but failed the
short-segment guard (see its *Result* section).

## Status of the evidence

- **The revision is motivated by Dataset 2's result.** Dataset 2 therefore cannot confirm it.
  It stays usable for development, and its rerun is reported as **exploratory**, never counted
  toward the decision.
- **Datasets 1, 3 and 4 have informed earlier pipeline decisions** (features, baselines, level
  window), but neither the filter nor this revision. Running them is **prospective validation of
  the revision**, not a test on untouched data.

## The one change

An explicit **bypass** candidate (`scale = inf`: ignore the absolute estimate, use the saccade sum
alone) joins the noise-scale grid 0.25–4. The scale, or the bypass, is chosen per axis on fit data
only, exactly as the fusion time constant (including tau = inf) is. Everything else is frozen as
run in revision 1: the model, the parameter fitting, the fit-part protocol, the level window.

Verified before this plan, on synthetic segments (`tests/test_state_space.py`):
- a reliable saccade sum with a poor absolute estimate selects the bypass and returns the saccade
  sum exactly;
- an accumulating saccade error with a useful absolute estimate selects a finite setting and
  halves the late-segment error.

## Comparison

Candidate: the revised filter (`kalman`, state-space version 2). Reference: the current
fixed-time-constant fusion (`fused`). Both run in the same protocol, on the same detected
movements, level windows, linear maps and cross-subject absolute estimates.

## Objective and test (confirmatory: Datasets 1, 3, 4 — 6 + 8 + 14 = 28 subjects)

- **Per-subject outcome:** untrimmed same-subject long-segment (32 s) fixation MAE, mean of H and
  V. Improvement `d = fused − kalman` (positive = the filter is better).
- **Primary statistic:** the dataset-balanced mean improvement `Δ`, the mean over the three
  datasets of each dataset's mean `d`. Each dataset counts equally, so Dataset 4's 14 subjects
  cannot carry a result the others contradict.
- **Primary test:** two-sided sign-flip permutation test on `Δ` — each subject's `d` flipped
  independently, 100,000 random flips, seed 0. One test, so no multiplicity across datasets.
- **Interval:** 95% bootstrap confidence interval of `Δ`, resampling subjects within each
  dataset, 10,000 resamples, seed 0.

## Decision rule

Adopt the revised filter **only if all hold**:

1. `Δ > 0` with permutation p < 0.05.
2. **Consistency:** no confirmatory dataset's mean long-segment change is worse than −0.10°.
3. **Short segments:** on each confirmatory dataset, same-subject untrimmed short-segment MAE
   (mean of H and V) is not worse than the current fusion by more than 0.10°.
4. **Unseen subjects:** on each confirmatory dataset, unseen-subject untrimmed long-segment MAE
   (mean of H and V) is not worse by more than 0.10°.

The tolerances are those of revision 1, unchanged.

## Reported whatever the outcome

Per dataset: mean change with its bootstrap 95% CI, subjects improved, every subject's change,
trimmed results (for the published comparison on Dataset 3), and per-axis results. Dataset 2
with the same metrics, labelled exploratory.

## Stopping rule

This is the one focused follow-up. If the rule is not met, the result is reported, the current
fusion stays, and no further filter variants are tried against these scores. The adaptive
(quantile) variant stays postponed. Gaze-aware drift correction would be a separate, later
experiment, and success here would not change the cross-subject absolute-gaze results.

## Deviations

None. Run once on all four datasets, analysed once by `scripts/state_space_validation.py`.

## Result

`reports/experiments/state_space/validation_v2.json`. Every existing result on all four datasets
is unchanged by the run; only the filter's rows were added.

**Primary (confirmatory, Datasets 1, 3, 4; 28 subjects):** dataset-balanced mean improvement in
untrimmed long-segment MAE **+0.144°, 95% CI [+0.083, +0.207], permutation p = 0.0017.**

| Dataset | Long: mean change [95% CI] | Subjects improved | Short: worse by | Unseen long: worse by |
| :--- | :---: | :---: | :---: | :---: |
| 1 (confirmatory) | −0.017° [−0.110, +0.060] | 3 / 6 | +0.017° | −0.034° |
| 3 (confirmatory) | **+0.347°** [+0.199, +0.507] | 7 / 8 | −0.168° | −0.524° |
| 4 (confirmatory) | **+0.102°** [+0.048, +0.167] | 13 / 14 | +0.006° | −0.113° |
| 2 (exploratory) | +0.134° [+0.016, +0.269] | 7 / 10 | +0.001° | −0.025° |

All four criteria hold. **Decision: adopt** the revised filter as the known-start fusion method.

Read with its limits:
- **The gain is not uniform.** Dataset 3 (free head) drives it; Dataset 4 is smaller but
  consistent (13 of 14); Dataset 1 shows no benefit — its interval spans zero, inside the
  tolerance.
- **The bypass does what it was added for.** On short segments it is chosen in most fits (Dataset
  2: 52 of 60 horizontal, 60 of 60 vertical), and short-segment error now matches the current
  fusion instead of exceeding it.
- **Dataset 2's numbers are exploratory for this revision.** The method is adopted on the
  confirmatory evidence; Dataset 2 motivated the bypass and cannot confirm it.
- **Scope:** known-start tracking only. The cross-subject absolute-gaze results are untouched.
