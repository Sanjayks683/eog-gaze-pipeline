# Gaze-aware drift baseline: exploratory record (not adopted)

Status: **exploratory development on Dataset 2 only; not pre-registered, not adopted, not
validated elsewhere.** Every number here comes from the development data and is optimistic for
the method. It is kept as a record of what was tried and why it stopped.

## The idea

The real-time pipeline subtracts a past-only 60 s robust line from each channel. A gaze offset
that lasts as long as that window is removed as drift, which is why the stress test's one-sided
recordings triple the error (README, "Range features when test gaze covers only part of the
screen"). The gaze-aware baseline is fitted to the channel *minus its estimated gaze
contribution* k·g(t), so a lasting offset that gaze explains stays in the cleaned signal
(`src/preprocessing/gaze_aware.py`). g is either the true gaze (an oracle, for the upper bound) or
the model's own estimate (the real method): a first, standard pass gives the estimate (context +
range features, out of fold for every subject, inner folds for the training subjects), and a
second pass is trained on gaze-aware features.

Protocol: the stress test's (`scripts/gaze_aware_drift.py`). XGBoost, weighted training, trained on
the other subjects' full recordings, 5 folds, scored on the test subject's full recording and on
recordings rebuilt so that gaze stays to the right or at the top. Fixation MAE, mean over 10
subjects, H / V in degrees.

## What happened, in order

1. **Version 1, oracle.** No gain at first, because the per-subject z-score subtracts the mean of
   each recording's first 10% (no recording in Datasets 1–4 has a marked rest period, so
   `get_rest_segment` falls back to it). That re-centring removes whatever offset the baseline kept.
   Channels from the gaze-aware hook were then z-scored by scale only (mean 0), since the causal
   baseline already sets the zero.
2. **Version 1, oracle and model**, with that fix: lower stress-test errors with every feature set
   (range features, right only H: 15.53° standard, 12.05° oracle, 13.96° own estimate), and little
   change on full recordings with range features (4.39 / 3.88 → 4.36 / 3.76 oracle).
3. **Control (`--gaze none`).** The standard baseline passed through the same hook, so the *only*
   change is the missing re-centring. It gave most of version 1's gains on its own (table below).
4. **Gain bug.** Version 1 estimated each channel's gain from 0.25 s changes, paired with no delay.
   The eye follows a cue ~0.2 s late, so most cue changes met no change in the signal yet, and gains
   came out 2.6–6.7 units/° where a fixation-level regression gives 12–21 (S1, S2, S3, S10), so only about a quarter of
   the gaze contribution was removed. Version 2 uses 1 s changes and fits the gaze-to-signal delay
   (0.12–0.25 s on every subject); the baseline's 1 s jitter fell from a median of 1.7–3.0° to
   0.12–0.45°. A synthetic test with a lagging eye now covers it (`tests/test_gaze_aware.py`).
5. **Version 2, oracle and model.** Below.

## Results (range features, the adopted set)

| Test recording | Standard pipeline | Control: no re-centring | Gaze-aware v2, oracle | Gaze-aware v2, own estimate |
| :--- | :---: | :---: | :---: | :---: |
| Full | 4.39 / 3.88 | 4.49 / 3.85 | 3.16 / 3.49 | 4.39 / 4.07 |
| Right only | 15.53 / 5.68 | 13.31 / 5.43 | 8.56 / 5.24 | 14.33 / 5.58 |
| Top only | 7.36 / 9.75 | 7.03 / 6.68 | 6.36 / 6.10 | 8.15 / 6.99 |

The fair reference for the gaze term is the control, which shares the missing re-centring. Against
it the realistic version is worse in every stress cell and in V on full recordings; on top-only
recordings its H error is higher for all 10 subjects. The gains here use the whole recording, which
favours the method; the causal version (`--gains causal`, built and tested but not run) can only
lose more.

**Why the oracle's gain does not transfer.** With the model's own estimate ĝ, the baseline absorbs
k·(g − ĝ) averaged over its window, so the cleaned signal carries the first pass's smoothed error
back into the second pass. The first pass is pulled toward the centre in exactly the recordings
where the method should help (15.5° H error right only), so there is little correct offset to keep
and a biased one to re-inject.

## What is left of it

- **Stopped.** Not frozen, not validated on Datasets 1, 3 and 4.
- **The re-centring finding stands on its own** and needs no gaze estimate. On normal Dataset 2
  recordings the change is neutral with the adopted features (4.39 / 3.88 → 4.49 / 3.85; the H change
  is S4 alone, +0.9°, every other subject within ±0.1°), and it lowers the stress-test error
  (right only H 15.53 → 13.31°, top only V 9.75 → 6.68°), though not for every subject (top only V:
  7 of 10 better by 4–6.5°, 3 worse by 1.7–2.5°). The subtracted constants are large and unrelated
  to gaze: the first 10% of the cleaned signal averages −9.5° (S4, H), +11.5° (S10, V) and +73.8°
  (S5, V, a start-up transient). Removing the re-centring also removes one non-causal step. It
  would change every dataset's headline numbers, so it is a candidate for its own pre-registered
  test, not adopted here. It was then tested under `docs/recentring_plan.md` and adopted for the real-time
  track (Datasets 1, 3 and 4 confirmatory).

Results: `reports/experiments/gaze_aware/dataset2/` — `gaze_aware_v1_{oracle,model}.json` (the
under-estimated gains), `gaze_aware_v2_{none,oracle,model}.json`.
