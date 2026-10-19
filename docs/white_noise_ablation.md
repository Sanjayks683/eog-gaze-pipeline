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
