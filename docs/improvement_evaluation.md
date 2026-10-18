# Bounded improvement evaluation, 2026-10-18

Written before running either follow-up. All four datasets and their previous results have
already informed development. These follow-ups are exploratory, not new independent confirmation.
Original model results, candidate scores and adoption decisions remain versioned.

## Separate axis selection

For each existing outer fold, independently select the H and V configuration with the lowest
corresponding inner-fold error. Use the saved outer predictions of those configurations.
No test targets or test errors enter selection. Evaluate the fixation and RMSE criteria, on
all four datasets for the current real-time, offline and fully causal tracks.

Evaluate once. Replace the common real-time selection policy only if neither axis gets worse
on any dataset and the dataset-balanced mean improvement exceeds 0.01 degrees. Otherwise keep
the current policy and publish the full exploratory comparison; do not cherry-pick a policy
per dataset. Report subject-level changes and intervals, with p-values explicitly exploratory.

## Causal scale follow-up

The previous causal experiment identified scale estimation, rather than filtering alone, as
the main accuracy cost. A single follow-up will evaluate a longer, 200-second causal scale
estimation period in place of the frozen 100-second one. The rest of preprocessing and the
XGBoost configurations stay fixed to those selected by the original inner folds. This evaluates
a practical intervention without another broad search. Model fits use the GPU.

This follow-up does not amend the earlier causal plan or relabel its failure. No dataset is
untouched. Report changes relative to the 100-second causal reference and the retrospective
headline, including warm-up and all-window RMSE. Retain the candidate as an optional experiment
only if no dataset/axis gets worse by more than 0.10 degrees relative to the causal reference
and the dataset-balanced mean fixation MAE improves. It does not automatically replace the
headlines or the nested causal results: the fixed configurations were not reselected under
the new normalization.

## Result: separate axis selection

Evaluated once from the saved predictions, with every choice made from inner-fold scores.
Current real-time fixation MAE H / V (degrees):

| Dataset | Shared configuration | Separate axes |
| :--- | :---: | :---: |
| 1 | 1.402 / 1.744 | 1.458 / 1.660 |
| 2 | 4.308 / 3.752 | 4.371 / 3.799 |
| 3 | 3.945 / 3.700 | 3.981 / 3.700 |
| 4 | 0.909 / 1.243 | 0.885 / 1.243 |

The dataset-balanced mean error increased by 0.0117 degrees. Decision: do not replace the
shared policy. The full offline and causal comparisons, per-subject values, both metrics and
per-fold selections are in reports/experiments/axis_selection/. Their isolated improvements
are not used to cherry-pick a different policy for individual datasets.

## Result: causal scale follow-up

Five outer-fold GPU fits per dataset, using exactly the original causal run's inner-selected
configurations. The first three completed results were verified and reused when resuming the
run; redundant Dataset 4 preprocessing was interrupted before its model fits and replaced
by an exactly equivalent parallel feature cache. No completed dataset evaluation was repeated.

| Dataset | Causal scale 100 s, MAE H / V | Causal scale 200 s, MAE H / V | RMSE 100 s H / V | RMSE 200 s H / V |
| :--- | :---: | :---: | :---: | :---: |
| 1 | 1.537 / 1.709 | 1.414 / 1.701 | 4.004 / 2.886 | 3.965 / 2.892 |
| 2 | 4.497 / 3.858 | 4.487 / 3.828 | 7.567 / 5.800 | 7.574 / 5.789 |
| 3 | 3.965 / 3.731 | 4.040 / 3.647 | 6.946 / 5.803 | 7.052 / 5.735 |
| 4 | 0.916 / 1.235 | 0.892 / 1.225 | 2.970 / 3.255 | 2.973 / 3.266 |

The dataset-balanced average fixation MAE improves by 0.0267 degrees. Neither axis worsens by
more than 0.10 degrees relative to the causal reference. Decision: retain as an optional causal
experiment, without replacing the retrospective headlines or the earlier nested causal run.

There is no uniform improvement: Dataset 3 horizontal gets worse by 0.074 degrees while V
improves by 0.084, and some all-window RMSE scores rise. Most subject-bootstrap intervals
include zero. For example, Dataset 1's H improvement is 0.123 degrees, CI [-0.037, 0.284],
with 4 of 6 subjects improving. Do not claim confirmed statistical superiority or a universal
gain. The new scale was not followed by a new inner configuration search.

Source: reports/experiments/causal_scale200/summary.json and each dataset's results.json.
All subject-level changes, comparisons against the retrospective headline, and warm-up
analyses are saved. Predictions remain in the ignored data/processed_causal_scale200 folder.

Reproduction: scripts/causal_scale_followup.py --xgb-device cuda --resume. Optional preparation
of the largest cache: scripts/precompute_scale_followup.py --dataset dataset4 --workers 8.
