# Gate A · BLOCKED · C03 exploratory decision

**Sameer retains C03. Sanjay reviews. C04 remains on hold.**
Prof. T. S. Pradeep Kumar’s sign-off is pending. No approved operating
envelope or validated fallback. All 285 day-9 decisions lacked a common
supported action. See [the support audit](evidence/C03.md#support-veto).
Neither a successful software test nor an observation box establishes safety.

## Addendum B evidence register

The V3.1 handbook is external per [project notes](raw_materials/idea_sparse.md).
No copy was located in the repo, local search, saved files or relevant email
attachments. Addenda B–C reconciliation is **BLOCKED**. This register covers
the supplied requirements. Exact item numbering, completeness and the
identities behind B5–B7 remain unverified.

| Check | Status | Evidence and scope |
|---|---|---|
| Two-machine replay | PASS | [C01](../handoffs/C01.yaml), [C02](evidence/C02.md), historical only |
| Pinned resources and mechanical windows | PASS | [C03 preflight](evidence/C03.md), five matching hashes |
| Fresh C01 and C02 simulation | PASS | [Linux replay](evidence/C03.md), C02 additional-day statuses unavailable |
| Two distinct interventions | PASS | [C01 paired response](../handoffs/C01.yaml), all three responses above zero replay noise |
| Operating limits and action authority | BLOCKED | [Plant config](../configs/plant.yaml), no approved source |
| Target and subset acceptance | BLOCKED | [Matched results](evidence/C03.md), weak subsets and undercoverage |
| Per-action interval estimates | PASS | [48 results](evidence/C03.md), descriptive only |
| Clean common action | BLOCKED | [Support veto](evidence/C03.md#support-veto), 0/285 |
| Unsupported case and intersection logic | PASS | [Synthetic tests](../tests/test_c03.py) only |
| Recorded-control fallback and alert | PASS | [One step](evidence/C03.md#live-day-9-shadow-replay--step-60), fmi2OK, 1.3212 s |
| Safe recovery | BLOCKED | No approved recovery criterion or independent safety validation |
| Runtime feasibility | BLOCKED | Estimate below, no measured C03 decision deadline check |
| Upstream permission | BLOCKED | UNCONFIRMED, [pinned README](https://github.com/wfzheng/AlphaDataCenterCooling/blob/1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2/README.md) requests citation, no root license seen |
| B5 | BLOCKED | Search log L1–L4, required reference unknown |
| B6 | BLOCKED | Search log L1–L4, required reference unknown |
| B7 | BLOCKED | Search log L1–L4, required reference unknown |
| Mentor approval | BLOCKED | [Manifest](../handoffs/C03.yaml), pending |

## Prior evidence and limits

Linux amd64 and Windows x64 each reported four successful warmups and
1,152 fmi2OK steps. Nominal repeat maximum difference was zero. For
pair_high_low minus pair_low_high on Tchw_supply, windows 60–89 and
144–173 averaged +0.199998545669 and −0.199998539573 K on Linux. Windows
differed by at most 5.5e-11 K on those means despite different CSV hashes.
This demonstrates tracking beyond replay noise. Condenser return moved −0.480933 and +0.486644 K and supply moved
−0.277303 and +0.280293 K on the new Linux replay.

[The C01 intervention](../experiments/c01_pilot.py) supplies the only
candidates, 285.95 and 286.15 K. The [Alpha Gym source](https://github.com/wfzheng/AlphaDataCenterCooling/blob/1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2/AlphaDataCenterCooling_Gym/alphaDataCenterCoolingEnv.py#L295-L300)
defines observation boxes 282.15–295.15 K chilled and 273.15–318.15 K
condenser. Lines 353–355 give a nonnegative setpoint with infinite upper
bound. FMU modelDescription.xml has no finite setpoint bounds. None
establishes a thermal safety limit. Do not use observed extrema as limits.
**Operating candidate set is empty by policy** until approved thresholds
exist. This says nothing about physical feasibility.

## Target decision and narrower claim

**Narrow to forecasting research.** The direct command achieved 0.000041 K
MAE on each candidate for chilled supply, better than every Ridge variant.
For condenser return the full model beat action-only at both setpoints
but lost to persistence at low (0.445584 vs 0.358144 K). At high, omitting
flow raised return error from 0.298170 to 0.426049 K. Omitting Mchw gave
0.288340 K but still failed the flow support check. High-action return
coverage spanned 76.19–94.05% across models. The full predictor alone
also fails support. Preselect new independent days covering comparable
operating regimes before testing any narrowed claim.

Use Tcw_returnPipe as the exploratory primary forecast and Tcw_supply as
a stress test. Keep Tchw_supply as a tracking control. C02 nominal direct
action MAE was 0.0000532 K versus about 0.00132 K for full Ridge on a
different fold. These are not matched comparisons. On day 9, return MAE
was 0.29175 K full and 0.29657 K without flow versus 0.35881 K persistence.
Supply full MAE was 0.18984 K versus 0.22727 K persistence. On the C01
high-low fold, supply MAEs were 0.24686 full, 0.26100 without Mchw and
0.25166 without flow. The low action sometimes lost to persistence.
Return without Mchw degraded 5.5% on the opposite fold. C02 flags are
exploratory. Retain every hypothesis for the veto. Do not drop weak ones
after evaluation. If subsets fail, restrict to a single full predictor
on trusted telemetry, report forecasting accuracy and abstain on suspect
inputs. Withdraw redundancy, localization and autonomous recovery claims.

Defer wider setpoints and tower fan changes pending documented constraints
and new matched trials. Consider tower outlet temperatures only if
condenser observability remains weak. Chiller power is useful for a future
energy objective. Neither is exposed by observe(). Both need a revised
sensor inventory and proxy audit before use.

## Reproduction and acceptance

Follow [HANDOFF](../HANDOFF.md). [C03 input counts](evidence/C03.md) are
schedule support only. Day 7 fits standardized Ridge (alpha 10), day 8
calibrates, day 9 evaluates. C03 refits without C02 weights or past
controls, including Head_required. Use three recent samples of each retained
sensor and the proposed action. Omit all lags and derived proxies per
[sensor rules](../data/sensors.yaml). Persistence is an offline reference
even when its target is omitted. Action-only uses the command for chilled
supply and fit-day action-conditional means for both condenser targets.

For each target, action and hypothesis, log counts, MAE, RMSE, baseline
MAEs, full width and empirical coverage in metrics.csv. Use the sorted
absolute calibration residual at rank ceil(0.95 × (m + 1)). Require at
least 19 fitting and calibration rows each and reject states outside
action-specific fit feature ranges. Marginal ranges cannot guarantee joint
support. Correlated steps from one calibration day cannot guarantee 95%
coverage, simultaneous validity or robustness to shifts. No conservative
exception applies. Any missing hypothesis or interval crossing a bound
vetoes that candidate. No approved thresholds for count, state support,
error, coverage, width, thermal bounds, slew or recovery time were found.

At day 9 step 60, shadow.json records the clean schema intersection,
missing-Mchw rejection and operating abstention. The fallback emits a
local alert then advances one 300 s simulator step under recorded controls
independent of predictions. It logs wall latency, status and resulting
temperatures. This is a replay baseline. A validated independent controller,
alert delivery, response deadline and recovery duration remain open.
See [the run record](evidence/C03.md) for all intervals and the failed clean intersection.

## Compute estimate

C01 initialization including warmup took 2.776–4.277 s and complete
episodes took 185.274–199.025 s on this Mac. The C03 episode took
262.236 s including 8.452 s initialization. Screening took 0.768 s at
one decision. No deadline has been approved. Reference C01 totals
of 41.126 s on Linux and 38.890 s on Windows severely underestimate
this host's cost. The six timed commands here took 2806.674 s combined
including C02 model fitting and pytest. Allow two additional three-day
ablations at 262.236 s per episode plus a 30% buffer over the whole run.
(2806.674 + 6 × 262.236) × 1.30 ≈ 95 minutes, excluding setup. Cached
observations reduce costs for purely offline ablations. Measure extra
training costs separately if fitting additional model families.

## Literature search log · 22 December 2026

Web and arXiv screening. These are provisional comparators. Mapping to
B5/B6/B7 requires the handbook. No exhaustive novelty conclusion.

| ID and query | Source and full-text status | Consequence |
|---|---|---|
| L1 · Safety of Linear Systems under Severe Sensor Attacks arxiv | [Tan et al., Theorem 2](https://arxiv.org/pdf/2409.08413), full PDF available, theorem inspected | One input satisfying constraints across plausible states already exists for linear dynamics. Ridge intervals do not inherit its proof. |
| L2 · secure control safety multiple hypotheses sensor attacks barrier function common control actions arxiv | [Tan et al., Secure Safety Filter](https://arxiv.org/abs/2505.06845), full text sections III and feasibility discussion inspected via index | Prior work collects robust constraints and solves for a control input. C03 screens two fixed commands and abstains. Common feasibility alone is insufficient novelty. |
| L3 · conformal prediction dynamic time series EnbPI Xu regression time series arxiv | [Xu and Xie](https://arxiv.org/pdf/2010.09107), full PDF available, method screened | EnbPI uses bootstrap ensembles and time-series assumptions. The fixed day split is a simpler diagnostic without those guarantees. |
| L4 · data center cooling AlphaDataCenterCooling Zheng reinforcement learning arxiv | [Wu et al., Applied Energy 380, 125100](https://www.sciencedirect.com/science/article/pii/S030626192402484X), metadata and upstream README only, full text unverified | Credit the existing testbed. Evaluate any future contribution through matched condenser outcomes and abstention costs. |
