# Does modelling the absolute estimate's error as a persistent bias matter? (exploratory ablation)

Written on 2026-10-19, before any run. **Exploratory and post hoc:** every dataset has been seen
before, so this is not a pre-registered test, and no adopted method changes because of it. It is
reported whichever way it comes out, because the paper's central claim depends on it.

## Question

The adopted state-space fusion (`src/evaluation/state_space.py`, revision 2) models the absolute
estimate's error as a persistent AR(1) bias (90% of its variance) plus a white part (10%), so that
consecutive, similarly biased estimates are not treated as independent evidence. Its pre-registered
validation compared it only with the fixed-time-constant fusion (+0.144°, 95% CI 0.083–0.207°).
Nothing has tested the persistence itself.

## The one change

`WHITE_FRACTION = 1.0`: the same total error variance (`scale * sigma_u**2`) is treated entirely as
independent white noise, so the bias state stays at zero and the update is an ordinary Kalman filter
with white observation noise. Everything else is identical: the fitted `q_jump`, `q_drift` and
`sigma_u`, the scale candidates (0.25–4) and the bypass, chosen per axis on the fit data in the same
way. `--white-noise-absolute` in `scripts/known_start_fusion.py` and `scripts/known_start_paper.py`;
results go to `reports/experiments/state_space/white_noise/`, never over the adopted results.

## Comparisons (fixed now)

1. **Cross-subject fusion** (`known_start_fusion.py`, the setting of the pre-registered validation).
   Per subject, untrimmed same-subject long-segment MAE (mean of H and V), white-noise filter minus
   adopted filter (positive = the persistent bias helps). Dataset-balanced mean over Datasets 1, 3
   and 4, with the same two-sided sign-flip permutation test (100,000 flips) and subject bootstrap
   95% CI as `scripts/state_space_validation.py`; Dataset 2 reported separately. Also: short
   segments, trimmed results, subjects improved. Unseen-subject results are not computed
   (`--no-unseen-refit`), because only the same-subject protocol is compared.
2. **Within-subject fusion** (`known_start_paper.py`, the estimator of the paper's Table III). The
   same difference for the pre-registered candidate, long and short segments, Datasets 2 and 3
   (the datasets with published results) and Datasets 1 and 4.

**Sanity check before reading the comparison:** every estimator that does not use the filter (the
saccade sum, the fixed fusion, the cross-subject model alone) must reproduce the adopted runs'
results exactly; otherwise something other than the variance split changed and the run is invalid.

## How it will be reported

As measured, in the paper and README, labelled exploratory. If the persistent bias does not help,
the paper does not claim that it does: the fusion remains the contribution, and "bias-aware" is
described as a design choice rather than a demonstrated cause of the gain.

## Result (run once, 2026-10-19)

**Sanity check passed:** every estimator that does not use the filter is identical in the adopted and
the white-noise runs, so only the variance split differs. Difference = white-noise filter MAE minus
adopted filter MAE (mean of H and V, degrees); positive = the persistent bias helps.

| Long 32 s segments | Cross-subject fusion | Subjects better with bias | Within-subject (paper's estimator) | Subjects better with bias |
| :--- | :---: | :---: | :---: | :---: |
| Dataset 1 | −0.05 [−0.11, −0.01] | 2 / 6 | −0.02 [−0.07, 0.02] | 3 / 6 |
| Dataset 2 | +0.26 [0.13, 0.40] | 9 / 10 | +0.33 [0.20, 0.47] | 10 / 10 |
| Dataset 3 | +0.59 [0.19, 1.07] | 6 / 8 | +0.47 [0.21, 0.78] | 8 / 8 |
| Dataset 4 | +0.00 [−0.02, 0.02] | 7 / 14 | +0.03 [0.01, 0.04] | 11 / 14 |

- **Primary statistic** (cross-subject fusion, dataset-balanced over Datasets 1, 3 and 4, as in the
  pre-registered validation): +0.18° (95% bootstrap CI 0.04–0.34°), sign-flip permutation p = 0.10.
  Not significant by the test the earlier validation used.
- **Where it matters:** on the two datasets where the absolute estimate's error is large (Datasets 2
  and 3, about 4° fixation MAE), the persistent bias lowers long-segment error by 0.26–0.59°, and
  with the paper's within-subject estimator every subject improves (10 of 10 and 8 of 8). Where the
  absolute estimate is already accurate (Datasets 1 and 4, 1–2°), the two are equivalent (within
  ±0.05°; Dataset 1 slightly favours white noise).
- **Short segments:** within ±0.11° everywhere; the bypass is chosen in most short-segment fits.
- **What it means for the paper:** modelling the absolute error as persistent is supported where it
  should matter — when the absolute estimate is far less accurate than the saccade sum — and is
  neutral otherwise. It is not a uniform improvement, and the evidence is exploratory. Fusion itself
  still does most of the work: with the white-noise filter the paper's estimator would score
  3.90 / 3.52° (Dataset 2) and 4.03 / 3.66° (Dataset 3) on long segments, still below the published
  5.23 / 6.59° and 4.64 / 6.10°.

Results: `reports/experiments/state_space/white_noise/ablation.json` (analysis:
`scripts/white_noise_ablation.py`).
