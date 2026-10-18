# Matched published-filter benchmark: source audit and remaining work

Status on 2026-10-18: **not implemented or evaluated; missing source details**.
Existing models and numerical results are unchanged. This is a work checkpoint, not a
simulation result or a claim that the published filters have been reproduced.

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

## Sources needed to resume

| Source | Why needed | Access checked |
| :--- | :--- | :--- |
| Barbara et al., **EOG-Based Gaze Angle Estimation Using a Battery Model of the Eye**, EMBC 2019, pp. 6918-6921, DOI 10.1109/EMBC.2019.8856323 | Eye-model constants, electrode-cornea/retina geometry and electrode-position fitting delegated by Section 3 / Appendix B.1 of the 2023 paper | [University record](https://www.um.edu.mt/library/oar/handle/123456789/91746) marks the PDF Restricted Access; publisher retrieval was unavailable |
| Barbara et al., **Modelling of Blink-Related Eyelid-Induced Shunting on the Electrooculogram**, ETRA 2021, DOI 10.1145/3448018.3457994 | Channel-dependent shunting calibration and blink process covariance, delegated by Section 3 / Appendix B.2 of the 2023 paper | [University record](https://www.um.edu.mt/library/oar/handle/123456789/91741) marks the PDF Restricted Access; direct publisher PDF request returned HTTP 403 |

The [2022 thesis record](https://www.um.edu.mt/library/oar/handle/123456789/107543)
offers only a No Access file, not the thesis. The related 2020 extended-Kalman-filter paper
(DOI 10.1145/3379156.3391357) also could not be retrieved from the publisher. No author
implementation was located in the repository, dataset page or searches; that does not prove
none exists. No access restriction was bypassed and no author was contacted.

Please supply the two full-text PDFs above, or the authors' implementation and its calibration
instructions. A full thesis may also resolve the dependencies, but must be inspected first.
These sources are prerequisites, not a guarantee that every numerical choice will be disclosed.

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
