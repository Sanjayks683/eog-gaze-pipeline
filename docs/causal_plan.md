# Pre-registered plan: a fully causal real-time pipeline

Written and committed **before** any feature matrix or model has been built with the causal
preprocessing, on any dataset. It follows the format of `docs/recentring_plan.md`.

## Status of the evidence

- **No run has used the candidate**, on any dataset. Its code and unit tests (commit b3911a7) use
  synthetic signals only; the descriptive checks below look at the preprocessing of the real
  recordings (notch decisions, scales), never at gaze error.
- **Dataset 2 is development data.** The pipeline was designed on it, so it cannot confirm. It is
  run in the same single run, reported in every table, labelled, and never part of the decision.
- **Datasets 1, 3 and 4** informed earlier pipeline decisions (features, baselines, the nested
  selection, the z-score without re-centring), but none has been run with the candidate. Running
  them is **prospective validation**, not a test on untouched data.

## The question

The real-time track's drift baseline and features use only past samples, but three preprocessing
steps look ahead (README, "What real-time means here"; manuscript, Section 3.3 and Limitations):

1. the 30 Hz low-pass is zero-phase (`filtfilt`, forward and backward);
2. the per-subject z-score scale is the standard deviation of each recording's first 10% (80–126 s;
   no recording marks a rest period), applied from the first sample;
3. the 50 Hz notch is applied when the whole recording's spectrum shows mains noise.

**What does making all three causal cost?** The answer is measured once, with a rule fixed here for
whether the causal pipeline replaces the current one as the real-time headline.

## The one change

**Candidate:** `scripts/nested_cv.py --track realtime --no-recentre --causal`, which turns on the
three switches of commit b3911a7 together (`src/config.py`, `src/preprocessing/`):

| Step | Current (reference) | Causal (candidate) |
| :--- | :--- | :--- |
| Low-pass (`lowpass_causal`) | 4th-order Butterworth, 30 Hz, forward and backward (`filtfilt`): zero phase, −6 dB at 30 Hz | The same filter run once forward (`lfilter`, started in steady state at the first sample): −3 dB at 30 Hz, −21 dB at 50 Hz (−42 dB now) |
| Z-score scale (`zscore_causal`, `zscore_causal_sec` = 100 s) | Standard deviation of the recording's first 10%, applied to every sample | Each sample divided by the standard deviation of its recording from the start up to and including that sample; frozen once 100 s have elapsed, so from then on it is the first 100 s's. The first sample, which has no scale yet, is set to 0 |
| Notch (`notch_causal`, `notch_decision_sec` = 30 s) | Applied (zero phase) when the whole recording's spectrum shows a spike at 50 Hz (`has_mains_spike`) | The same test on the first 30 s only; if positive, the notch, run once forward, replaces the signal from 30 s on |

The context features' baseline differences, which the reference divides by the first-10% scale,
are divided sample by sample by the same running scale. With the re-centring already off on the
real-time track (`docs/recentring_plan.md`), no mean is subtracted in either arm.

**Reference:** the adopted real-time pipeline, the switches at their defaults: the committed
`reports/experiments/nested_cv/<dataset>/realtime_no_recentre/` results.

**Unchanged:** the past-only robust-line drift baseline, windows and features, the nested candidates
and folds (30 / 60 / 120 s baselines × engineered / context / range (/ range + head on Dataset 3) ×
all / weighted / fixation training windows, outer 5-fold, inner 4-fold), the XGBoost settings, the
configs (`configs/dataset{1,2,4}_range_causal_weighted.yaml`,
`configs/dataset3_range_head_causal_weighted.yaml`) and the device (GPU, as every committed nested
result).

**Choices made without data.** 100 s for the scale's freeze lies between the current first-10%
lengths (80–84 s on Datasets 2 and 3, 117–126 s on Datasets 1 and 4), so that after the warm-up the
scale rests on about as much data as now; a streaming system cannot know a recording's length, so
it cannot use 10% of it. 30 s for the notch decision gives the spectrum fourteen half-overlapping
4 s segments. Neither value was compared with another.

**What the causal version adds in latency.** The single-pass low-pass delays the signal by its
group delay (scipy `group_delay`, `scripts/causal_validation.py`): 13.2 ms at 0 Hz, 13.5 ms on
average over 0–10 Hz, 14.1 ms at 10 Hz, at most 22.2 ms below 30 Hz; a step reaches half height
after 15.6 ms. The zero-phase filter has no delay but uses as many milliseconds of the future. The
notch would add 0.1 ms below 10 Hz. A 300 ms window's estimate is available at its end, which the
two arms share.

**Verified before this plan** (`tests/test_causal_preprocessing.py`, commit b3911a7; synthetic
signals):
- each causal step is causal: changing every sample after any point never changes an earlier
  output (low-pass, running scale with and without re-centring, notch with and without a spike),
  and truncating the input gives the same prefix;
- end to end through `build_feature_matrix` (drift baseline, filters, z-score, engineered, context
  and range features, with a notch that fires), with the three switches on no feature row of a
  window that ends by sample k changes when every later sample is replaced, before and after the
  warm-up; with the switches off it does;
- at their defaults the switches give exactly the earlier outputs (`filtfilt`, the first-10% scale,
  the whole-recording notch decision) and leave the feature-cache and checkpoint fingerprints
  unchanged;
- the running scale equals the standard deviation of the samples so far, and the first 100 s's after
  the freeze.

## Reference check, run before this plan

`scripts/causal_validation.py --check-reference` (`reports/experiments/causal/reference_check.json`;
it uses only the current pipeline). For each dataset, under its reference run's config and the
switches at their defaults:

| Dataset | Cache fingerprints, 30 / 60 / 120 s | Rebuilt 30 s matrix vs the reference run's cache | Channel-recordings | Notch applied: whole recording / first 30 s |
| :--- | :---: | :---: | :---: | :---: |
| 1 | match / match / match | identical (max difference 0.0) | 24 | 0 / 0 |
| 2 | match / match / match | identical (0.0) | 60 | 0 / 0 |
| 3 | match / match / match | identical (0.0) | 48 | 0 / 0 |
| 4 | match / match / match | identical (0.0) | 252 | 0 / 0 |

- **The reference stands as committed:** with the new code at its defaults, every feature matrix of
  the reference runs has the fingerprint of the cache those runs used, and the one rebuilt (the
  30 s baseline that every reference fold selected) is bit-identical to it. No reference run is
  repeated.
- **The notch takes no part in this experiment.** On no recording and channel does the current
  rule (whole recording) or the causal one (first 30 s) find mains noise, so the notch is applied in
  neither arm and its switch changes nothing. It stays in the candidate, so that the candidate is
  the complete causal pipeline, but the measured cost is that of the low-pass and the scale.
- **How the running scale compares with the first-10% one** (ratio, median and range over every
  channel-recording; descriptive, not gaze error):

| Dataset | at 10 s | at 30 s | at 60 s | at 100 s (frozen) |
| :--- | :---: | :---: | :---: | :---: |
| 1 | 0.80 (0.44–1.08) | 0.98 (0.59–1.29) | 1.00 (0.70–1.24) | 1.03 (0.88–1.06) |
| 2 | 0.86 (0.53–1.29) | 1.02 (0.76–1.27) | 1.03 (0.85–1.11) | 0.99 (0.92–1.07) |
| 3 | 0.77 (0.12–1.31) | 0.97 (0.18–1.40) | 1.01 (0.16–1.12) | 0.99 (0.92–1.16) |
| 4 | 0.79 (0.30–1.51) | 0.99 (0.41–1.65) | 1.02 (0.55–1.32) | 1.00 (0.58–1.07) |

  After the freeze the scale is within 8% of the current one on most channels (the widest, 0.58 on
  one Dataset 4 channel, is a stretch between 100 s and the end of its first 10%). Earlier it is
  noisier: around 10 s it is typically 20% smaller and on single channels up to 8 times smaller
  (Dataset 3), so the warm-up is where any cost of the causal scale should show.

## Runs

| Run | Config | Command | Output |
| :--- | :--- | :--- | :--- |
| Dataset 1, nested, real time, causal | `configs/dataset1_range_causal_weighted.yaml` | `scripts/nested_cv.py --track realtime --no-recentre --causal` | `reports/experiments/nested_cv/dataset1/realtime_no_recentre_causal/` |
| Dataset 3, nested, real time, causal | `configs/dataset3_range_head_causal_weighted.yaml` (head pose, as the headline) | same | `.../dataset3/realtime_no_recentre_causal/` |
| Dataset 4, nested, real time, causal | `configs/dataset4_range_causal_weighted.yaml` | same | `.../dataset4/realtime_no_recentre_causal/` |
| Dataset 2, nested, real time, causal (development) | `configs/dataset2_range_causal_weighted.yaml` | same | `.../dataset2/realtime_no_recentre_causal/` |
| Attribution (exploratory, after the four runs) | the same configs | `scripts/causal_validation.py --attribution` | `reports/experiments/causal/attribution.json` |
| Analysis | – | `scripts/causal_validation.py` | `reports/experiments/causal/validation.json` |

Each nested run writes new folders and caches (`data/processed_nested/<dataset>/realtime_no_recentre_causal*`);
no existing result is overwritten. The analysis, `scripts/causal_validation.py`, is committed with
this plan; its rule, warm-up split and delay are covered by `tests/test_robustness_scripts.py`. It
also checks that each run's saved predictions reproduce its results file and that both arms score
the same windows.

## Measures

- **Primary:** per subject, the real-time 5-fold cross-subject fixation MAE of the nested-selected
  model (inner fixation-MAE criterion, `nested_selected.fixation`, the headline), H and V
  separately. Cost = causal − current (positive = worse), averaged over subjects.
- **Warm-up (secondary):** the same predictions, fixation MAE per subject and averaged over
  subjects, with windows binned by the time their end lies after the recording's start: 0–10, 10–30,
  30–60, 60–100, 100–200 s and after 200 s; and split at 100 s, the scale's freeze, into the warm-up
  and the steady state (with each part's share of the fixation windows). This separates the cost of
  the running scale's warm-up from the cost that remains (the low-pass delay, and a scale from the
  first 100 s instead of the first 10%).
- **Filter delay:** the group delay above, in ms.
- **Attribution (exploratory):** for each dataset, the candidate the reference nested run selected in
  most outer folds (inner fixation criterion; a tie goes to the earliest fold's), scored on the outer
  folds with only the low-pass and with only the z-score made causal, beside the reference and the
  all-causal scores of the same fixed candidate. The notch is not refit: the reference check shows
  that no recording's decision changes it. Single steps need not add up to the whole.

## Decision rule

Adopt the fully causal pipeline as the real-time headline **only if**, on each of Datasets 1, 3 and
4 and on each axis, the mean per-subject cost is **at most +0.10°** (the tolerance of the
state-space and re-centring plans).

Otherwise the cost is reported per dataset and **both are kept**: the current pipeline stays the
headline, and the causal one is reported beside it as the strictly causal variant.

Dataset 2 is not part of the rule. If it alone is worse by more than 0.10°, that is said next to the
decision, which it does not change.

## Statistics (reported whatever the outcome; not part of the rule)

Through `compare` and `holm` from `scripts/subject_statistics.py`:
- paired by subject: two-sided Wilcoxon signed-rank tests on H, V and their mean; 95% bootstrap CI of
  the mean change (10,000 resamples of subjects, seed 0); subjects improved;
- Holm-Bonferroni over the confirmatory family: Datasets 1, 3, 4 × H, V, 6 tests. Dataset 2: raw
  p-values only. The warm-up split's tests are secondary, raw p-values only.

The rule uses the means, not the tests: "no more than 0.10° worse" is a margin question, which a
non-significant test cannot answer, and with 6 subjects the smallest two-sided Wilcoxon p is 0.031,
so Holm over 6 tests can never reach 0.05 on Dataset 1. The tests set how the result may be
described: "significant" only where the Holm-adjusted p < 0.05.

## Reported whatever the outcome

Per dataset (Dataset 2 labelled development): both arms' nested fixation MAE and all-window RMSE,
the cost on each axis with its CI, subjects improved and subjects more than 0.10° worse, every
subject's values, the candidates the nested selection chose in each fold in both arms, the
RMSE-criterion results, the change of every fixed candidate (median and range), the warm-up bins and
split, the filter delay, and the exploratory attribution.

## If the rule is met

- `scripts/nested_cv.py` `HEADLINE_RUNS["realtime"]` becomes `realtime_no_recentre_causal`. The
  switches' code defaults stay off, so every earlier result still reproduces.
- **Dataset 2's headline row changes** with the others, from the run above; the change is flagged
  explicitly here and in the README.
- `scripts/subject_statistics.py` (which reads `HEADLINE_RUNS`) and `scripts/make_figures.py` are
  rerun; the primary significance family is recomputed.
- README and `docs/manuscript_draft.md`: the real-time rows of the results summary and the nested
  sections; "What real-time means here" and the manuscript's methods (Sections 3.1 and 3.3: every
  step causal, the 13 ms filter delay, the running scale and its warm-up, the notch decision); the
  significance results; the non-causality limitation is replaced by the warm-up and the measured
  delay.
- Not rerun, and labelled as obtained with the non-causal preprocessing: the offline track (whose
  centred baseline looks ahead anyway), the stress tests, the deep models, known-start tracking, the
  within-subject protocol and the other robustness analyses.

## If it is not met

No headline number changes. The result is written here; the README's "What real-time means here"
note and a short results subsection give the causal pipeline's numbers and its cost per dataset
with a link; the manuscript's Section 3.3 paragraph and its Limitations bullet say that a causal
version was built and what it costs, with its delay and warm-up. A negative result is recorded the
same way as a positive one.

## Stopping rule

This is the one test. Whatever the outcome, no variants (another freeze time or notch window, a
robust or prior-based warm-up scale, another or a minimum-phase low-pass, a per-dataset choice) are
tried against these scores. A better warm-up estimator, if the warm-up turns out to carry the cost,
would be a new question with its own plan.

## Deviations

None so far.

## Result

Not yet run.
