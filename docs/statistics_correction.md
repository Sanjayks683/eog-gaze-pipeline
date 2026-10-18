# Correction to the published known-start comparison

Corrected on 2026-10-18, following review of revision 5306990.

The original analysis used independent-samples Welch tests to compare our subject means with
published means and standard deviations from the same EyeCon subjects. These are related
measurements. The original calculation used aggregate means/SDs without paired differences;
ignoring the pairing is not guaranteed to be conservative. The claim of significance on all eight
comparisons is withdrawn.

The current validation script reports descriptive differences from the published means and
does not perform inference across the unmatched published protocols. It retains the paired Wilcoxon comparisons with
our own reference estimator, for which the subject-level data exist. The old Welch values are
retained only in reports/experiments/known_start_paper/invalid_welch_archive.json, marked invalid
for inference. They must not be used as current evidence.

No trained model, prediction, error average, exclusion rule or adoption threshold changes.
Adoption was based on descriptive error thresholds, not the withdrawn tests. Historical plan
text below its correction notice records what was planned and reported, rather than evidence
that the tests were valid.

This remains an approximate within-subject replication. The evaluation-label thresholds use
the whole recording; anchor normalization uses the first 10% (which may be in a held-out part);
filtering is retrospective; and our error-dependent exclusions do not identify the same
segments the papers excluded. Matching an excluded percentage is a sensitivity analysis,
not a matched benchmark. Report all-segment scores alongside trimmed scores.

A statistical method-superiority claim needs compatible scoring/calibration and a valid paired
comparison. A lower reported mean alone does not establish it.

## Source-audit clarification, 2026-10-19

Tables 2 and 3 of both main papers DO contain rounded per-subject gaze errors. Earlier text
saying that the papers provide only aggregate means and SDs was incorrect and is corrected.
Those rounded subject means could support a comparison of the reported protocol-specific
scores, but they do not recover shared segment/scoring/exclusion masks. Such a test would not
by itself establish a fair matched comparison of methods. The inferential published comparison
therefore remains uncomputed, now explicitly for protocol incompatibility rather than a blanket
claim that per-subject numbers are unavailable. The earlier Welch tests remain withdrawn.
No numerical result or adoption decision changes. See
[the reconstruction audit](published_filter_benchmark.md) for the additional Dataset 3
same-session stationary-calibration requirement.

The assumptions are documented by SciPy:
[independent-samples summary test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind_from_stats.html)
and [related-samples test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html).
