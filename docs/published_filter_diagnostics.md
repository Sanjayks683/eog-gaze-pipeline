# Published-filter reconstruction: fit-only diagnosis

The numerical diagnosis is complete, but the reconstructed physical filter is **not
ready for the full parameter search**. A replay-sensitivity bug was corrected in an
isolated v2. It did not resolve the failures. A physical eyelid constraint was tested
and rejected because it introduced more failures. No established method, result, or
published-filter v1 artifact was overwritten.

The isolated diagnostic/correction code is frozen in local commit `d6c9314`.

## Checks and outcome

All ten Dataset 2 subjects were examined. Each model was calibrated on one recording
third and evaluated for numerical stability on that **same fit third**, for all three
thirds and eight long segments per third. These are 240 fit/segment evaluations per
variant, not 240 independent observations and not held-out accuracy estimates. The
fixed diagnostic settings were L=10, lambdas=(6,1,6). No test MAE was used for these
changes or for accepting/rejecting the constraint.

| Variant | Fit-segment evaluations | Failed evaluations | Decision |
| :--- | ---: | ---: | :--- |
| Frozen paper-derived v1 | 240 | 2 | Reproduced an instability without using test scores |
| Isolated replay correction v2 | 240 | 2 | Keep the code correction; do not claim improved accuracy/stability |
| v2 plus nonnegative eyelid projection | 240 | 6 | Reject this extension; do not adopt or tune on test scores |

Audit: [review.json](../reports/experiments/published_filter_diagnostics/review.json).
The audit requires every expected subject/case, verifies source hashes and complete
finite output for successful cases, and retains all failures. It also verifies that
every source dependency recorded by the original fixed-modal benchmark is unchanged.
The case files contain raw-data hashes. This is a diagnostic manifest audit, not a
fresh independent accuracy validation or a reproduction of author-supplied code.
The reviewed orchestration-tool hashes are recorded at audit time; tracing, parallelism,
and report guards were refined during diagnosis. Per-subject kernel hashes identify the
unchanged numerical implementation actually used in each run.

## Demonstrated code defect

After blink-onset replay, v1 explicitly resets gaze velocities and lid velocity when
entering fixation. It did not apply that same reset to their baseline sensitivities.
A velocity overwritten with zero cannot retain a nonzero derivative with respect to
baseline. `published_dkf_v2.reset_with_sensitivity` applies the state and derivative
resets together. A finite-difference test verifies all three mode resets and checks
that caller-owned derivative arrays are not mutated.

This defect belongs to the newly added physical reconstruction, not the established
XGBoost/fusion pipelines. The two observed fit failures remained in exactly the same
cases after this correction: S7 fit2/segment4 and S9 fit2/segment1. Consequently the
correction is not presented as an explanation for, or cure of, all 20 held-out
long-segment failures in the earlier benchmark.

## Reproduced failure mechanism

The frozen S7 fit-only trace stayed in blink mode for over 450 samples. Its eyelid
opening became approximately -498 degrees, although the model defines a fully closed
eye at zero degrees. The estimated baseline exceeded 128,000 microvolts before the
forced blink-to-fixation transition. That update proposed gaze above 14,000 degrees
and the existing physical-domain guard rejected the last remaining hypothesis.

The state/baseline covariance eigenvalues at that update were nonnegative and the
baseline sensitivity was finite and small. Thus this trace does not support blaming
that failure on a singular matrix or an exploding sensitivity recursion. It supports
an implausible blink-state/baseline trajectory followed by a failed transition.
S9 also failed a blink-to-fixation transition, with a baseline above 6,500 microvolts;
its eyelid opening immediately before rejection was positive. Not all failures can
therefore be attributed solely to a negative eyelid opening.

The additional S10 fit-only trace shows that individual saccade hypotheses can exceed
the 85-degree domain guard while other hypotheses survive and the segment completes.
A rejected hypothesis is not necessarily a failed segment. These observations do
not establish the cause of every earlier held-out failure or prove a defect in the
authors' filter.

## Rejected constrained extension

Barbara et al. (2021), Section 2.2, defines eyelid opening as decreasing to zero at
full closure. The exploratory extension projects a negative posterior eyelid state
to that boundary using its covariance, and transforms lid velocity, covariance, and
sensitivity consistently. It does **not** clip gaze to the target range. This is our
constraint, not a step claimed to be present in the published algorithm.

Unit tests check its active/inactive behavior, covariance positive-semidefiniteness,
unchanged non-blink gaze states, and finite-difference sensitivities. Both v2 and the
constrained version also finish a controlled 32-second synthetic sequence with repeated
saccades/blinks, noise, and baseline drift. Nevertheless the constraint produces six
real fit-segment failures versus two without it, including new failures on S6 and S10.
Passing synthetic checks is insufficient. This extension is retained as a negative
experiment and is not used for any headline result.

## Reproduce

Use the research environment and optional `requirements-benchmark.txt` dependencies.
The original physical tracker remains CPU/Numba; these diagnostics do not fit or
retrain XGBoost and do not require CUDA.

```text
python scripts/diagnose_published_filter.py --variant v1 --all-subjects --parts 0 1 2 --workers 4
python scripts/diagnose_published_filter.py --variant v2 --all-subjects --parts 0 1 2 --workers 4
python scripts/diagnose_published_filter.py --variant constrained --all-subjects --parts 0 1 2 --workers 4
python scripts/review_published_filter_diagnostics.py
python -m pytest tests -q -p no:cacheprovider
```

The trace uses a Python orchestration copy of the selected kernel with the same
compiled updates; it checks that instrumentation leaves diagnostic outcomes unchanged.
Per-subject reports are checkpointed after each examined segment. The audit rejects
incomplete reports instead of treating them as a complete successful scan.

Verification: the final full suite passed **200 tests** with 11 expected warnings;
all **311 JSON reports** parse with strict finite-number validation. The six targeted
diagnostic tests also passed separately. The largest new report is approximately
2.15 MB, and no data arrays or source PDFs were added to Git.

## Remaining work and stopping boundary

The planned large 81-setting fit/tune/test search has **not** been launched: the
calibration stability gate still fails. This does not prove that no setting or future
method could improve the results. It means the attempted correction has not established
a sufficiently reliable reconstruction for that larger comparison. Do not hide the
failures by discarding segments or report a surviving-subject mean as a full cohort.

Further faithful validation needs author reference outputs/parameters or resolution
of the documented calibration, initialization, and epoch-selection differences.
Dataset 3 additionally still lacks the same-session stationary calibration recordings
or fitted electrode parameters required by the 2024 method. Dataset-local matching
subject IDs are not permission to substitute Dataset 2 recordings.

The [official dataset page](https://www.um.edu.mt/cbc/ourprojects/eyecon/eogdataset/)
and [2023 repository record](https://www.um.edu.mt/library/oar/handle/123456789/115284)
were checked again during this follow-up. They did not list author reference code or
fitted calibration files. A public search did not locate them either; this is not
proof that no author implementation exists. The dataset page provides a contact for
queries. No author was contacted and no request was submitted on the user's behalf.

The existing validated project results can support writing the manuscript now with
the limitations in [the benchmark audit](published_filter_benchmark.md). An exact
published-DKF comparison and universal superiority claim remain unsupported.
