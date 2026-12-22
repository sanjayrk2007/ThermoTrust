# Gate A · BLOCKED · C03 exploratory decision

**Sameer retains C03. Sanjay reviews. C04 remains on hold.**
Prof. T. S. Pradeep Kumar’s sign-off is pending. No approved operating
envelope or validated fallback. All 285 day-9 decisions lacked a common
supported action. See [the support audit](evidence/C03.md#support-veto).
Neither a successful software test nor an observation box establishes safety.

## Addendum B evidence register

Handbook V3.1 Addenda B–C reviewed on 22 December. Repository
assignments supersede the original rotation. Sameer owns C03, Mukesh
completed C02 and Sanjay reviews. Target review date 27 December 2026.

| Addendum B criterion | Status | Evidence and remaining conditions |
|---|---|---|
| 1. Two-machine FMU replay | PASS | [Linux](../handoffs/C01.yaml) and [Windows](evidence/C02.md), pinned 300 s step, all OK. Linux checksum equality, Windows window differences below 5.5e-11 K. This is measured drift, no pre-agreed tolerance. |
| 2. Full nominal episode | PASS | [Replay](evidence/C03.md), 288 steps, first run 199.025 s including warmup. |
| 3. Distinct legal actions | PASS | [C01 pilot](../experiments/c01_pilot.py), two recorded simulator values with reversible response above zero noise. Simulation scope only. |
| 4. Informative sensor channels | PASS | [Inventory](../data/sensors.yaml) and [dependencies](evidence/C02.md). Three clean days with zero missing cells, see [alignment](evidence/C03.md#threshold-audit). |
| 5. Omit-one feasibility | BLOCKED | [Matched errors](evidence/C03.md), flow shift and insufficient independent calibration. |
| 6. Common-action feasibility | BLOCKED | [Support veto](evidence/C03.md#support-veto), invalid case abstains but 0/285 clean intersections. |
| 7. Constraints/fallback | BLOCKED | [Recorded fallback](evidence/C03.md), 1.3212 s, 30°C supplied after replay, no independent recovery validation. |
| 8. Compute budget | PASS | [Estimate](#compute-estimate), measured replay plus ablations and 30% reserve. |
| 9. Rights and provenance | BLOCKED | [Manifest](../data/alpha_resources.json), hashes verified. [Alpha](https://github.com/wfzheng/AlphaDataCenterCooling/tree/1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2) requests citation. No root license seen. Reuse and redistribution UNCONFIRMED. No third-party data used beyond Alpha. |
| 10. Literature gap | BLOCKED | [Search log](#literature-search-log--22-december-2026) and baseline mapping below. Full-text gaps and mentor choice of B5 remain. |
| 11. Mentor decision | BLOCKED | [Manifest](../handoffs/C03.yaml). No signed scope or conditional approval. |

The pilot preceded agreement on acceptable forecast error relative to
thermal margin, minimum useful clean availability and response criterion.
Do not set these retrospectively. Obtain mentor agreement before the next
pilot. Unknown states cannot count as safe. No C04 release.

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
Sameer relayed a mentor upper limit of **30°C (303.15 K)** after the run.
Sameer selected Tcw_returnPipe provisionally for the simulator. The mentor
did not name a channel. Neither candidate met the 303.15 K return
upper-interval test at any of 285 origins, even before the range veto. [Post-replay audit](evidence/C03.md#threshold-audit)
reports each sensor separately. Only condenser return exceeded 30°C.
Return exceeded 30°C on 275/288 steps and the fallback sample was 30.713°C. The original
operating check stays disabled until the output contract is complete.
Support and calibration independently veto both actions.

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
vetoes that candidate. The 30°C value does not resolve the missing channel approval,
margin, clean availability, response, slew or recovery criteria.

At day 9 step 60, shadow.json records the clean schema intersection,
missing-Mchw rejection and operating abstention. The fallback emits a
local alert then advances one 300 s simulator step under recorded controls
independent of predictions. It logs wall latency, status and resulting
temperatures. This is a replay baseline. A validated independent controller,
alert delivery, response deadline and recovery duration remain open.
See [the run record](evidence/C03.md) for all intervals and the failed clean intersection.

## Addendum C decision contract

The C03 bank includes all seven single-channel omissions for diagnosis,
beyond the handbook's suggested three-channel starting scope. One fixed
omission at a time, plus H0. No validated incompatibility rule or
conservative substitute exists. Retain every hypothesis. Missing data
do not disprove H0. Abstain and alert when no candidate survives.
No imputation, inferred head, derived energy or suspect history enters
the omitted fit. The logged candidate is known before the next observation.

The row intervals above are exploratory only. For a decision-grade bound,
freeze quality, subset, action-support group, training scales and tuned
horizon. Use one maximum absolute standardized error over eligible
origins, outputs and horizon per independent calibration episode. At
95%, n=1 implies rank 2, unavailable. The proposed minimum is 40 per
group. Both actions have one clean day and zero degraded days. No
validated pooled fallback exists. Abstain regardless of row coverage.
Disjoint tuning, degraded validation, selected-action joint trajectory
coverage and delayed recovery tests remain NOT RUN. No selected actions
means coverage after selection is undefined. Only score held actions
where actual continuation matches. One step does not establish safety.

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

Web and arXiv screening. No exhaustive novelty conclusion.

* **B5** selects one reconstruction. Adapt Kheradmandi and Down §III
  by selecting a residual-supported reconstruction before risk screening.
  Their sensor substitution with economic MPC is prior art. A fixed
  action bank with empirical intervals is an adaptation requiring mentor
  agreement. Match tuning, costs, fallback and persistence across methods.
* **B6** uses the same grouped intervals as the proposed policy. For
  each action and output, the smallest lower endpoint and largest upper
  endpoint satisfy identical box limits iff every retained interval does.
  Identical unsupported vetoes, prospective effort plus switching cost,
  deterministic tie-break and persistence therefore give the same
  decision and abstention. This is an equality control. A nontrivial
  matched closed-loop equivalence experiment remains NOT RUN.
* **B7** keeps the same hypotheses, models, gate, costs, persistence
  and fallback, replacing group-specific calibration with pooled episode
  scores. It tests grouping alone. No pooling rule has been validated.
  The proposed comparison concerns clean availability at matched
  thermal performance, not novelty of intersection or robust control.
  Never rank by realized energy. Freeze prospective cost before use.

| ID and query | Source and full-text status | Consequence |
|---|---|---|
| L1 · Safety of Linear Systems under Severe Sensor Attacks arxiv | [Tan et al., Theorem 2](https://arxiv.org/pdf/2409.08413), full PDF available, theorem inspected | One input satisfying constraints across plausible states already exists for linear dynamics. Ridge intervals do not inherit its proof. |
| L2 · secure control safety multiple hypotheses sensor attacks barrier function common control actions arxiv | [Tan et al., Secure Safety Filter](https://arxiv.org/abs/2505.06845), full text sections III and feasibility discussion inspected via index | Prior work collects robust constraints and solves for a control input. C03 screens two fixed commands and abstains. Common feasibility alone is insufficient novelty. |
| L3 · conformal prediction dynamic time series EnbPI Xu regression time series arxiv | [Xu and Xie](https://arxiv.org/pdf/2010.09107), full PDF available, method screened | EnbPI uses bootstrap ensembles and time-series assumptions. The fixed day split is a simpler diagnostic without those guarantees. |
| L4 · data center cooling AlphaDataCenterCooling Zheng reinforcement learning arxiv | [Wu et al., Applied Energy 380, 125100](https://www.sciencedirect.com/science/article/pii/S030626192402484X), metadata and upstream README only, full text unverified | Credit the existing testbed. Evaluate any future contribution through matched condenser outcomes and abstention costs. |
| L5 · Kheradmandi Down Data Driven Fault Tolerant Thermal Management sensor substitution | [ICNC 2020, §III A–B](https://www.cas.mcmaster.ca/~downd/ICNC2020.pdf), full text inspected | Single reconstructed measurement after isolation, candidate B5 comparator. |
| L6 · Yang An Unknown Input Multiobserver Approach attack selection observer | [Yang et al.](https://doi.org/10.1109/TCNS.2020.3029160), repository abstract only | Observer-bank estimation predates this work. Empirical Ridge forecasts carry no observer convergence result. |
| L7 · Fault-tolerant supervisory control of building condenser cooling water systems Ma Wang | [Ma and Wang](https://doi.org/10.1080/10789669.2011.568320), metadata and handbook abstract summary only | Condenser fault accommodation is established. Compare ambiguity handling explicitly. |
