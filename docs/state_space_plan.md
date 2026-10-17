# Pre-registered plan: state-space fusion for known-start estimation

Written and committed **before** any of the code or results it describes, so the decision rule
cannot be adjusted to fit the outcome. Changes after the first results must be recorded in the
"Deviations" section at the end, with their reason.

## Question

Does a state-space filter that models the error of each input explicitly beat the current
fixed-time-constant fusion of summed saccades with the cross-subject XGBoost estimate?

## What is compared (Dataset 2 first)

All four use the same detected movements, the same fitted level window and linear map, and the
same cross-subject absolute estimates (5-fold, never trained on the test subject).

| | Estimator | What it adds |
| :--- | :--- | :--- |
| a | **XGBoost alone** (`absolute`) | the absolute estimate, ignoring the known start |
| b | **Current fusion** (`fused`) | complementary filter, one time constant per axis |
| c | **State-space, constant noise** (`kalman`) | saccade-aware process noise, coloured absolute error |
| d | **State-space, adaptive noise** (`kalman_adaptive`) | absolute-error variance per window from quantile models |

Step d runs only if step c is implemented and the quantile models pass the coverage check below.

## Model (per axis)

The saccade sum `s(t)` (known start plus fitted map of summed displacements) and the absolute
estimate `x(t)` are combined through two error states:

- `e(t)` — the saccade sum's accumulated error. Exactly 0 at the known start. It jumps at each
  detected movement (variance `q_jump`, the per-movement displacement error) and diffuses slowly
  between movements (variance `q_drift` per second).
- `u(t)` — the absolute estimate's error, **modelled as a persistent AR(1) bias**, not white noise,
  because XGBoost is computed from the same EOG and its errors are correlated in time
  (correlation time `T_u`, stationary SD `sigma_u`), plus a small white part `r`.

Observation at each new absolute estimate: `z = s − x = e − u + v`. The estimate is `s − ê`.

This is the reviewer's main point made explicit: the two inputs are not treated as independent.

## Fitting (no test data, ever)

- **Same subject:** every parameter is estimated on the fit part of the recording only, as the
  linear map and level window already are. `sigma_u` and `T_u` come from the absolute estimate's
  residuals on the fit part; `q_jump` and `q_drift` from a regression of the saccade sum's squared
  error on movement count and elapsed time; one scale factor on the measurement noise is chosen
  from a fixed grid by fit-part error, as the fusion time constant is.
- **Unseen subjects:** fitted on the other subjects only.
- **Adaptive variant:** quantile XGBoost models (5% and 95%) trained in the same cross-subject
  folds. They are used only if the nominal 90% interval covers 85–95% of fixation windows on
  held-out *training* subjects (inner folds), and with any crossing quantiles reordered.

## Metrics

- **Primary:** untrimmed (all segments) same-subject long-segment (32 s) fixation MAE, mean of H
  and V, on Dataset 2.
- **Secondary:** trimmed long-segment MAE (for comparison with the published filters, which report
  trimmed numbers); unseen-subject long-segment MAE; short-segment MAE; per-axis results.
- **Statistics:** per-subject paired comparison against current fusion (b): mean change,
  subjects improved, two-sided Wilcoxon signed-rank test.

## Decision rule

Adopt the state-space filter (c, or d if it runs and beats c) **only if all of these hold** on
Dataset 2:

1. The primary metric improves on current fusion for at least 7 of 10 subjects, with Wilcoxon
   p < 0.05.
2. Neither short-segment MAE nor unseen-subject long-segment MAE gets worse by more than 0.10°.

Otherwise the result is reported as negative, the current fusion stays, and **no further variants
are tuned against Dataset 2's test scores**. If adopted, the method is then applied unchanged to
Datasets 1, 3 and 4 as confirmation, and reported whatever it shows there.

## What this will not claim

- Nothing about estimation without a known start: that is a separate experiment (sustained
  off-centre gaze is where it would fail).
- Nothing about the cross-subject absolute-gaze headline, which this does not touch.

## Deviations

None yet.
