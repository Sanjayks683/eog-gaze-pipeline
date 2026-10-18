# Matched published-filter benchmark: source audit and remaining work

Status on 2026-10-19: the user supplied both missing papers. The bounded Dataset 2
paper-derived reconstruction check is complete and independently audited. **The exact
published-method benchmark is not complete**: numerical failures prevent a full-cohort
long-segment score, and Dataset 3 needs unavailable same-session stationary calibration.
Existing method results are unchanged. This is not author-supplied code or an exact replication.

Follow-up: [fit-only numerical diagnosis](published_filter_diagnostics.md) reproduced
the instability on calibration data, corrected a replay-sensitivity bug in an isolated
v2, and rejected a nonnegative-lid extension. Stability still fails, so the full search
has not been launched. The frozen v1 results below remain unchanged.

## Completed Dataset 2 reconstruction check

Frozen source: local commit `b24156c`. All 10 subjects, six within-subject part orderings,
and 6,420 short/long segment evaluations were processed. The reconstructed tracker runs
on the CPU with Numba; the frozen XGBoost anchor models were fitted on CUDA. The run took
387.5 seconds. Every saved physical-filter segment error was independently recomputed
from saved predictions and raw targets, with maximum difference **0.0 degrees**.

| Task | Frozen own-data fusion, untrimmed H / V | Paper-derived DKF reconstruction, untrimmed H / V |
| :--- | :---: | :---: |
| Short segments, all 10 subjects | 1.094 / 1.342 degrees | 1.396 / 2.113 degrees |
| Long segments, all 10 subjects | 3.328 / 3.431 degrees | **Not available: 20 / 480 evaluations failed** |

There were no short-segment numerical failures. The long-segment failure rate is 4.17%
of fold/segment evaluations, not 20 independent subjects or necessarily 20 unique windows.
All failures are retained. Only three subjects had every long evaluation succeed; their
conditional mean is **not** presented as a full-cohort score. No paired inferential claim
against the published DKF is made, and the reconstruction does not replace the current method.
The source papers also discuss numerical instability/outlier removal, but their exclusions
do not identify a shared mask for this experiment.

The candidate and reference were rerun on the same segment manifest. All four all-segment
subject-summary comparisons reproduce the previous Dataset 2 results to their saved rounding
(largest discrepancy 0.000050 degrees). Thus this experiment did not improve or change the
existing headline numbers; it is additional comparison evidence with explicitly limited scope.

Artifacts: [cohort review](../reports/experiments/published_filter_benchmark/dataset2/fixed_modal_v1/review.json),
[audit](../reports/experiments/published_filter_benchmark/dataset2/fixed_modal_v1/audit.json),
[results](../reports/experiments/published_filter_benchmark/dataset2/fixed_modal_v1/results.json),
and one per-subject JSON with calibration and matched segment errors in the same folder.
Per-sample predictions remain in ignored `data/processed_published_filter/` files.

The frozen run can be audited with `python scripts/audit_published_filter_benchmark.py`.
Its simulator is `scripts/published_filter_benchmark.py`; `--resume` refuses changed source,
data or settings. Full reproduction uses the frozen source revision, main requirements plus
`requirements-benchmark.txt`, and the public Dataset 2 files. The optional accelerator was
installed into the ignored experiment runtime, without altering the established Python packages.
No copyrighted PDF was copied into Git, and nothing was pushed.

## What is already available

The nested cross-subject experiments, known-start fusion experiments, closer within-subject
experiments and bounded accuracy follow-ups have completed. See
[the statistics correction](statistics_correction.md) and
[the follow-up results](improvement_evaluation.md) for the current interpretation.

The remaining comparison is a reimplementation of the published multiple-model dual Kalman
filter (DKF), evaluated against our frozen candidate on shared data partitions and scored
samples. Our state-space fusion and the detected-saccade reference are **not** that DKF.

The supplied main papers were inspected locally:

- Barbara et al., BSPC 86 (2023), 105282, stationary head:
  [DOI](https://doi.org/10.1016/j.bspc.2023.105282).
  The methods and Appendices A/B specify the dual updates, mode switching and several
  covariance-estimation steps, but delegate essential calibration to earlier papers.
- Barbara et al., BSPC 90 (2024), 105868, moving head:
  [DOI](https://doi.org/10.1016/j.bspc.2023.105868).
  Its VOR model extends the stationary-head framework; it does not replace those dependencies.

The full TEMoD conference paper was also accessible from the
[conference proceedings](https://www.paperhost.org/proceedings/embs/EMBC21/files/1060.pdf).
This recovers the target-enabled de-drifting procedure, but still delegates the eye/electrode
model calibration to the 2019 battery-model paper.

## Source-access audit (2026-10-18; resolved by user-supplied PDFs on 2026-10-19)

| Source | Why needed | Access checked |
| :--- | :--- | :--- |
| Barbara et al., **EOG-Based Gaze Angle Estimation Using a Battery Model of the Eye**, EMBC 2019, pp. 6918-6921, DOI 10.1109/EMBC.2019.8856323 | Eye-model constants, electrode-cornea/retina geometry and electrode-position fitting delegated by Section 3 / Appendix B.1 of the 2023 paper | [University record](https://www.um.edu.mt/library/oar/handle/123456789/91746) marks the PDF Restricted Access; publisher retrieval was unavailable |
| Barbara et al., **Modelling of Blink-Related Eyelid-Induced Shunting on the Electrooculogram**, ETRA 2021, DOI 10.1145/3448018.3457994 | Channel-dependent shunting calibration and blink process covariance, delegated by Section 3 / Appendix B.2 of the 2023 paper | [University record](https://www.um.edu.mt/library/oar/handle/123456789/91741) marks the PDF Restricted Access; direct publisher PDF request returned HTTP 403 |

The [2022 thesis record](https://www.um.edu.mt/library/oar/handle/123456789/107543)
offers only a No Access file, not the thesis. The related 2020 extended-Kalman-filter paper
(DOI 10.1145/3379156.3391357) also could not be retrieved from the publisher. No author
implementation was located in the repository, dataset page or searches; that does not prove
none exists. No access restriction was bypassed and no author was contacted.

The supplied PDFs were read, including their equations and calibration sections. The 2019
paper specifies the 25 microvolt-metre factor and the electrode-fitting objective; the
2021 paper specifies shunting calibration and blink process covariance. Its eyelid cubic
coefficients are not printed: the seven blue vector markers in Figure 2 were digitized
through the plot axes, giving approximately 38.55, 42.67, 46.57, 53.35, 56.14, 60.22 and
60.86 degrees at vertical gaze -30 through +30 degrees in 10-degree increments.

The eye radius is fixed to 12 mm, following
[Ishida et al. (2015)](https://doi.org/10.14326/abe.4.21), cited by the 2019 paper.
PD and screen distance come from each subject's PD.mat and Dist_screen.mat, not guesses.
Angles inside the physical filter use radians; raw EOG uses microvolts.

### Remaining Dataset 3 provenance limitation

The 2024 paper's Section 3.7.2 states that electrode positions were calibrated using
separate stationary-head recordings acquired in the same session. The public Dataset 3
folder and its data description provide only the moving-head recording, geometry metadata,
targets and head pose/position. The extra stationary calibration recordings are absent.
Do not substitute Dataset 2 subjects with the same local IDs: their identity/session and
electrode placement are not established. Exact Dataset 3 replication still needs those
recordings or the authors' calibrated electrode parameters.

## Frozen initial Dataset 2 experiment, before inspecting held-out accuracy

This is an exploratory reconstruction, not a preregistration or an independent validation
set. All datasets have already informed development. The existing candidate stays frozen.

- Validate synthetic geometry/Jacobians, recovery of electrode locations and shunting,
  covariance symmetry/PSD, switching probabilities, known-start fixation preservation,
  and absence of test-target inputs in the tracking kernel.
- First perform a bounded fixed-settings reconstruction check on all Dataset 2 subjects,
  all six fit/tune/test part orderings, short and long segments. Use published Table 1's
  modal settings: short L=12 and lambdas (fixation, saccade, blink)=(6,1,3);
  long L=10 and lambdas=(6,1,6). The short blink mode is tied, resolved to the
  smaller blink multiplier. These are frozen published settings,
  not a new tune-part optimization; do not claim a matched hyperparameter-search budget.
- Use the current within-subject protocol's common segment IDs, known starts and scored
  samples. Report every segment; do not omit numerical failures or independently trim
  each method before comparison. The primary result is untrimmed. No superiority claim
  follows merely from a lower aggregate mean.
- Fit geometry/noise/shunting on the subject's fit part only. Automatic fit-part EOG labels
  replace unavailable manual calibration epochs. TEMoD uses a training-only bootstrap:
  first fit electrode positions from local potential changes, then align predicted potential
  steps at the mean channel-velocity peak, interpolate blink residuals and reconstruct db6
  approximation coefficients. Preserve and report the distinction from author calibration.
  Calibration uses all usable epochs in that fit part, rather than reproducing the authors'
  manually selected 66-saccade/33-blink calibration set. The absolute candidate likewise has
  access to its fit part. This is a common available-information boundary, not identical
  training-epoch selection. Its continuous two-input calibration regression includes an intercept.
- Use the same retrospective 30 Hz low-pass convention as the current comparison. This
  benchmark does not establish streaming causality. The candidate also retains its documented
  first-10% normalization and whole-recording preprocessing decisions.
- Use the total-derivative recursion in the baseline filter, the shared pre-update innovation,
  restricted mode-state covariances, one-switch sequence paths, adaptive pruning and blink
  replay. Joseph covariance updates, small covariance eigenvalue floors, finite-distance guards
  and rejection of nonfinite/out-of-range hypotheses are explicit numerical implementation
  choices. Report failure counts and do not clip output to target support.
- Freeze initial state covariance at the paper's identity blocks and baseline covariance
  1e-5 I in the stated implementation units. The paper does not supply unit-tagged numerical
  initialization matrices; this is an explicit assumption, not verified author initialization.
- Compare against an identical rerun of our frozen candidate and reference on the shared
  manifest; independently verify reproduction of their saved all-segment subject summaries.
  Save calibration diagnostics, source hashes, settings, segment errors and run status.
- Inspect reconstruction quality before a larger tuning study. Poor agreement with published
  numbers is a failed reproduction check, not evidence that the original filter is weak.
  Do not tune reconstruction choices on held-out test errors to repair agreement.

No Dataset 3 DKF+VOR score will be labelled a faithful reproduction without the missing
same-session stationary calibration. The geometric VOR transformation is unit-tested, but
this alone does not implement/validate the complete 2024 baseline.

### Verification coverage

The final full suite passed **194 tests** (11 expected warnings). Targeted checks also cover
deliberate saved-prediction corruption and prevent reporting an incomplete-subject average
as a full-cohort result. Three synthetic tracking/Jacobian tests also passed with JIT disabled.
All 279 JSON reports parse with strict finite-number validation. Unit checks cover geometry,
observation Jacobians, synthetic parameter recovery, dual updates and transition probabilities;
the synthetic integration check tracks saccades and a blink without supplying true modes.
The real-data audit verifies source hashes (allowing exact Git LF/Windows CRLF equivalents),
every scoring-index hash and every saved physical prediction error. This is not validation of
the unavailable author implementation or of the full Dataset 3 controller.

### What remains, rather than claiming the simulation is wholly finished

The initial Dataset 2 reconstruction and audits above are complete. They are not the full
fit/tune/test reimplementation: the 81-setting L/lambda search and original cross-subject
modal tuning procedure were not rerun. Before treating this as a published baseline, its
calibration/initialization and long-segment numerical behavior need comparison with author
reference parameters or outputs; merely selecting new settings to improve already-viewed
test errors is not that validation. The original manual epochs/exclusion masks are also absent.
Dataset 3 additionally requires the same-session stationary calibration data/parameters and
the complete, validated head-movement probability controller. These are explicit remaining
limitations, not silently completed tasks. No claim of an exact matched published benchmark
or universal superiority is supported by this initial reconstruction check.

## Implementation and evaluation checklist after access is resolved

1. Map each implemented equation and calibration step to its source. Identify any remaining
   unspecified constants, initialization choices, training annotations and numerical safeguards.
   Do not silently replace the battery/shunting model with a linear observation model.
2. Implement the stationary-head battery model, fixation/saccade/blink state filters,
   baseline parameter filter, sensitivity recursion, sequence probabilities, pruning and merging
   in an isolated module. Test geometry, Jacobians, covariance updates and switching on
   controlled synthetic examples before fitting recordings.
3. Add the 2024 head geometry and VOR model with explicit coordinate and unit checks.
   Dataset 3 targets are already face-frame angles; do not subtract head pose from them again.
4. Freeze the current candidate and a shared fit/tune/test manifest before viewing new method
   scores. Use all six within-subject third orderings, shared segment IDs, known starts,
   scored sample indices and calibration information. Keep calibration and tuning out of
   the test part. Audit retrospective preprocessing and evaluation-label dependencies;
   document or resolve them for both methods instead of claiming strict isolation by default.
5. Run reproduction sanity checks for Dataset 2 first, followed by Dataset 3. Distinguish
   reproduction of the method under a shared protocol from exact reproduction of the
   paper's selected segments, annotations and exclusions, which are not currently available.
   Investigate discrepancies rather than tuning on test errors to match a published mean.
6. Save per-segment and per-subject errors for every method. Use all shared segments as the
   primary analysis. If reporting exclusions, apply the same declared segment mask to all
   methods and label it secondary; independently dropping each method's worst errors is not
   a matched comparison. Matching an excluded percentage does not recover the paper's mask.
7. Use paired subject-level comparisons, effect sizes, subject-bootstrap confidence intervals
   and correction over declared comparison families. Treat this as exploratory: all datasets
   have already informed development. Do not restore the withdrawn independent-samples tests
   or infer paired significance from published means and SDs.
8. Save code, settings, provenance and results separately under
   `reports/experiments/published_filter_benchmark/`. Preserve current reported results.
   If essential details remain missing, label the implementation approximate and do not use
   it as evidence of superiority over the faithfully reproduced published DKF.

The paper can use the completed experiments with their present qualifications. A claim of
statistically established superiority over the published DKF remains unsupported until a
valid matched comparison or compatible published paired outputs are available.
