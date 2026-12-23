# C05 action and operating-regime support

**Development metadata only.** Reproduce with `python -m experiments.c05_split` from the repository root. Each unit is one source window, regardless of schedule. Times delimit the first start and last end in simulator seconds. Windows are not contiguous. Chiller columns count the active unit, in order 1 through 6.

| Frozen partition | Windows | Trajectories | Time span (s) | Chillers 1–6 | Quarters | Unseen quarter × chiller |
|---|---:|---:|---|---|---|---:|
| Train | 26 | 52 | 3693900–15444300 | 4 / 5 / 4 / 3 / 4 / 6 | Q1 14, Q2 12 | 0 |
| Tune | 8 | 16 | 15962700–17949900 | 3 / 0 / 1 / 2 / 2 / 0 | Q3 8 | 8 |
| Calibration | 9 | 18 | 18381900–21665100 | 1 / 3 / 1 / 2 / 0 / 2 | Q3 9 | 9 |

| Recorded setpoint | Train steps / windows | Tune steps / windows | Calibration steps / windows |
|---|---:|---:|---:|
| 285.95 K | 386 / 15 | 0 / 0 | 0 / 0 |
| 286.15 K | 1674 / 15 | 0 / 0 | 0 / 0 |

These are nominal manifest counts over all 288 steps per window, before lag alignment. Counts for one action can share windows with the other. They cannot establish executed or seeded support. Q3 tests a temporal shift. All six chiller identities occur in training, yet every held-out regime label is new. The two checks answer different questions.

## Alternatives considered before observation access

| Chronological train / tune / calibration | Training end (s) | Tune / calibration unseen windows | Training chiller counts | Calibration deficit at best |
|---|---:|---|---|---:|
| 22 / 8 / 13 | 12420300 | 8 / 13 | 4,5,4,3,4,2 | 27 |
| **26 / 8 / 9** | 15444300 | 8 / 9 | 4,5,4,3,4,6 | 31 |
| 29 / 6 / 8 | 16481100 | 4 / 5 | 5,5,4,5,4,6 | 32 |

All three designs have identical recorded candidate counts. Earlier splitting includes all six chillers in calibration but leaves just two chiller-6 training windows. Later splitting improves regime overlap by training on three Q3 windows and reduces both held-out sizes. We chose the full Q1–Q2 training boundary for a transparent forward shift with at least three training windows per chiller. This exploratory stress test cannot establish exchangeability. None meets calibration requirements. Future changes require a versioned design and separate review. Do not select a split from held-out errors.

## Combined-support audit

[C04](C04.md) found disjoint condenser-flow intervals for 574/903 window comparisons (63.6%) and disjoint q05–q95 intervals for 654/903 (72.4%). Action-conditional central disjointness reached 728/903 and 700/903 respectively. These are earlier pairwise findings. Combined training support remains unresolved.

**NOT RUN on real observations** for every subset, including H_omit_Mchw and H_omit_VolumeFlowRate_cw. Missing results include aligned per-action counts, feature violations, joint distances and support by chiller, schedule and time. Run `python -m experiments.c05_support` as described in [C05](C05.md). Read the ignored `artifacts/c05/support.json` only after successful execution.

1. Pool both training schedules by exact logged command in K, including noncandidate controls for diagnostics only. Use the same partition and a separate training scaler for each subset. Require all retained lags and the previous control to be valid. Count invalid held-out rows as unsupported.
2. For each valid training row find its Euclidean nearest neighbour among same-action training rows from **other windows**, excluding both schedules of its own window. Coordinates are standardized lags and previous applied setpoint. Masks, candidate, labels and metadata do not contribute distance. Take the higher empirical 95th percentile within each source, then the higher 95th percentile across sources. This gives sources equal weight in setting the radius. Fewer than two source windows gives no usable radius.
3. Compare each valid held-out point to the pooled same-action training box and nearest training neighbour. Geometric support requires all coordinates inside inclusive training ranges and distance at most the radius. An unseen regime is flagged separately by zero same-regime windows. A geometric match does not certify that regime. Neither threshold is a safety limit or a calibrated probability. Correlated lags and sparse sources can distort distances.
4. Inspect totals by subset, partition and action. Distinct window counts deduplicate schedules within each metric. Never add them across actions or subsets. Rows break down counts by source, start, regime, chiller and schedule. Training counts repeated on these rows describe a shared reference. Range and joint violations can overlap. Missing diagnostics indicate an unavailable comparison. Unsupported cases remain in the logged denominator, including actions with no reference. Never screen them out of downstream evaluation.
