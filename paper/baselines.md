# Baseline & Comparator Catalog (`B0`–`B7` and `Proposed`)

This specification documents all nine matched policies executable in `SYNTHETIC_ONLY` shadow replay under `configs/c14.yaml`, `configs/c15.yaml`, `configs/cost.yaml`, and `recovery/state_machine.py`. No policy is authorized for plant actuation (`control_authorized: false`), and all thresholds below reflect synthetic benchmark boxes (`[298, 302]`, `[293, 297]`, `[284, 288]` K), not approved plant limits.

## Shared Assumptions Across Policies

- **Candidate menu**: `LOW = 285.95 K` (normalized effort `1.0`), `HIGH = 286.15 K` (normalized effort `0.0`).
- **Switching cost**: `0.25` when `action != previous_k` (deterministic tie-break prefers `previous_k`, then menu order).
- **Predictor & C09 causal inputs**: Frozen C08 Ridge/ARX bank (`alpha = 0.1`, `300 s` horizon) and frozen 5-fold grouped OOF C09 monitor rules (`alarm_z = 4.0`, `exclusion_z = 8.0`).
- **Shared fallback & persistence**: C13 `Recovery(Timing(2, 2, 2))` two-stage persistence (`ESCALATED` with `RecordedSchedule` logging on any failure/abstention/timeout/incomplete evidence -> `2` non-failing wait steps -> `2` `FULL`/`PARTIAL` steps -> `CONSERVATIVE` -> `2` `FULL` steps -> `NORMAL`).

---

## Policy Definitions

| Policy | Code Module | Hypothesis Scope | Uncertainty Bound | Residual / Fault Handling | Key Caveat / Status |
|---|---|---|---|---|---|
| `B0` | `recovery/nominal.py`, `recovery/fallback.py` | None | None | External `Tchws_set_CHI_recorded` replay | No candidate optimization or recovery claim |
| `B1` | `recovery/baselines.py` | `H0_full` only | Point prediction | Escalates at `VALID` `z >= 4.0` or missing residual; holds `previous_k` if point-feasible | Fails open to escalation under benign missingness; blind to unmodeled sensor fault |
| `B2` | `recovery/baselines.py` | `H0_full` only | Point prediction | Minimizes `effort + switch` cost without residual gating | Relies on uncalibrated `H0_full` point forecast |
| `B3` | `recovery/baselines.py` | `H0_full` only | Point prediction | `z < 4`: cost hold; `4 <= z < 8`: `CONSERVATIVE` max box-margin; `z >= 8`: escalate | Identical to `B1` when `z < 4`; diverges under active alarms |
| `B4` | `recovery/baselines.py` | `H0_full` only | **Pooled** C10 quantile (`mode="pooled"`) | Requires `MIN_WINDOWS >= 40` pooled count; no grouped substitution | Complete abstention (`4,560/4,560`) under `8.1361 K` pooled quantile |
| `B5` | `recovery/strong.py` | **Single selected retained hypothesis** `h*` | **Grouped** C10 quantile for `h*` | Picks highest availability (`VALID` > `DIAGNOSTIC_ONLY`), lowest `max_normalized_residual` (`H0_full` tie-break) | **Literature adaptation `PENDING` mentor review** (`BLK-015`/`BLK-016` single-hypothesis hazard) |
| `B6` | `recovery/strong.py` | All C09 retained hypotheses (unanimous) | **Grouped** outer box `[min lo_h, max hi_h]` | Requires complete unanimous interval authorization (`LOW` & `HIGH`) before C11 ranking | **Mathematically & empirically equivalent to `Proposed`** (`0/7,410` mismatches) |
| `B7` | `recovery/strong.py` | All C09 retained hypotheses (unanimous) | **Pooled** C10 quantile across every retained `h` | Unanimous support + unanimous pooled bounds inside box limits | Complete abstention (`4,560/4,560`) contrasting pooled vs grouped calibration |
| `Proposed` | `recovery/gate.py`, `recovery/strong.py` | All C09 retained hypotheses (unanimous) | **Grouped** C10 per-`(h, quality, supported)` | Unanimous intersection `C(x)`, agreement index `D`, C11 cost ranking, fail-closed C13 persistence | Same outcomes as `B6`; zero empirical safety/calibration claim (`BLK-004`) |

---

## B5 Literature Adaptation & Documented Deviations

In [literature_gap.md](evidence/literature_gap.md), adaptive fault-tolerant cooling baselines (`Kheradmandi & Down (2020)`, `Wang et al. (2001)`, `Tan et al. (2024)`) motivate a strong adaptive comparator (`B5`) that commits to a single diagnosed/lowest-residual hypothesis before decision screening. Because only metadata/project notes were reviewed (no full-text reproduction claimed) and `alpha`-plant actuation is blocked, our C15 `B5` implementation fixes **zero-tuning-trial** causal rules (`configs/c15.yaml`):

1. **Deviation 1 (Disjoint subset selection vs fault identification/isolation)**: `B5` selects `h*` causally among C09 `retained_hypotheses` by `(availability_rank, max_normalized_residual, H0_tie_break)` instead of tuning a separate fault classifier or closed-loop bank switcher.
2. **Deviation 2 (Shared grouped conformal intervals & C13 persistence)**: Rather than an adaptive LQR/MPC safety filter (`Wabersich & Zeilinger (2018)`), `B5` screens `h*` using C10 grouped intervals (`(h*, quality[h*], "supported")`) and the exact shared `Recovery(2, 2, 2)` machine, flagging `CONSERVATIVE` whenever `len(feasible) == 1`, `evidence_availability != "VALID"`, or `alarm_active` is set.
3. **Observed hazard (`BLK-015` & `BLK-016`)**: Even on clean tuning trajectories (`4,560` origins), `B5` selects `H_omit_Tcw_returnPipe` at **`2,919` (`64.01%`)** origins vs `H0_full` at **`193` (`4.23%`)**, because omitting `Tcw_returnPipe` reduces the 2-target `max_normalized_residual` even when no sensor is faulty. This increases `B5` shadow selections (`645/4,560` vs `76/4,560` for `Proposed/B6`) precisely by dropping consensus protection.
4. **Review status**: **`b5_literature_adaptation_review: PENDING`** — mentor sign-off is required before claiming literature fidelity or empirical comparator fairness.

---

## Matched Synthetic Results (`SYNTHETIC_ONLY`, `seed=42`, `0` tuning trials)

### Clean Synthetic Tune (`16` episodes / `8` windows / `4,560` origins per policy)

| Policy | Screen Accepts | Alerts | Backup Ticks | `NORMAL` | `CONSERVATIVE` | `ESCALATED` | Shadow `285.95 / 286.15` K |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` | `4,560` (rec.) | `0` | `4,560` | — | — | `—` | `912 / 912` rec. (`2,736` other) |
| `B1` | `1,440` | `3,120` | `3,709` | `333` | `518` | `3,709` | `319 / 532` |
| `B2` | `1,454` | `3,106` | `3,675` | `356` | `529` | `3,675` | `160 / 725` |
| `B3` | `1,440` | `3,120` | `3,709` | `333` | `518` | `3,709` | `319 / 532` |
| `B4` | `0` | `4,560` | `4,560` | `0` | `0` | `4,560` | `0 / 0` |
| `B5` | `1,000` | `3,560` | `3,915` | `282` | `363` | `3,915` | `122 / 523` |
| `B6` | `548` | `4,012` | `4,484` | `41` | `35` | `4,484` | `0 / 76` |
| `B7` | `0` | `4,560` | `4,560` | `0` | `0` | `4,560` | `0 / 0` |
| `Proposed` | `548` | `4,012` | `4,484` | `41` | `35` | `4,484` | `0 / 76` |

### C06 Quality Fixtures (`10` episodes / `10` windows / `2,850` origins per policy)

| Policy | Screen Accepts | Alerts | Backup Ticks | `NORMAL` | `CONSERVATIVE` | `ESCALATED` | Shadow `285.95 / 286.15` K |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` | `2,850` (rec.) | `0` | `2,850` | — | — | `—` | `570 / 570` rec. (`1,710` other) |
| `B1` | `786` | `2,064` | `2,365` | `196` | `289` | `2,365` | `202 / 283` |
| `B2` | `801` | `2,049` | `2,332` | `216` | `302` | `2,332` | `106 / 412` |
| `B3` | `786` | `2,064` | `2,365` | `196` | `289` | `2,365` | `202 / 283` |
| `B4` | `0` | `2,850` | `2,850` | `0` | `0` | `2,850` | `0 / 0` |
| `B5` | `596` | `2,254` | `2,445` | `189` | `216` | `2,445` | `67 / 338` |
| `B6` | `329` | `2,521` | `2,788` | `38` | `24` | `2,788` | `0 / 62` |
| `B7` | `0` | `2,850` | `2,850` | `0` | `0` | `2,850` | `0 / 0` |
| `Proposed` | `329` | `2,521` | `2,788` | `38` | `24` | `2,788` | `0 / 62` |
