# ThermoTrust Research Blocker Registry

- **Authoritative machine-readable source**: [handoffs/blockers.yaml](../handoffs/blockers.yaml)
- **Current status snapshot**: Gate A **`BLOCKED`** · C08 exploratory implementation **`READY`** · Upstream permission **`UNCONFIRMED`** · Mentor signoff **`PENDING`** · Final evaluation **`PENDING`** · Statistical independence verified **`FALSE`**.

## Scientific Review Milestones

| Milestone | After Checkpoint | Primary Review Focus |
|---|---|---|
| `M_C08` | `C08` | Omit-one empirical feasibility, predictor bank accuracy, `BLK-001` / `BLK-002` / `BLK-003` / `BLK-013` |
| `M_C10` | `C10` | Hypothesis manager, abstention rates, `BLK-005` / `BLK-007` / `BLK-008` |
| `M_C15` | `C15` | Calibration strategy decision & sample-size feasibility (`BLK-004`) |
| `M_C20` | `C20` | Upstream rights, literature comparator freeze `B5`/`B6`/`B7` (`BLK-009` / `BLK-010`) |
| `M_C25` | `C25` | Pre-final-evaluation freeze, failure accounting (`BLK-006` / `BLK-011`) |
| `M_C30` | `C30` | Final evaluation readiness on protected `fresh_reserved` split (`BLK-012`) |

## Active Blocker & Finding Register

| ID | Type | Category | Severity | Status | Owner | Milestone | Summary |
|---|---|---|---|---|---|---|---|
| `BLK-001` | `research_blocker` | `action_support` | `HIGH` | `OPEN` | Sanjay | `M_C08` | Limited 8-hyp common-action support (`785/4,560` both, `2,322/4,560` any, `2,238/4,560` neither) |
| `BLK-002` | `scientific_finding` | `action_support` | `HIGH` | `OPEN` | Sanjay | `M_C08` | Two zero-support tune windows (`exp_chi3_17863500`, `exp_chi5_17172300`) |
| `BLK-003` | `research_blocker` | `empirical_validation` | `MEDIUM` | `EXPLORATORY_COMPLETE` | Sameer | `M_C08` | C08 real-data bank verified (32/32 SHA-256); negative findings logged; Criterion 5 = `PARTIAL` |
| `BLK-004` | `research_blocker` | `statistical_calibration` | `CRITICAL` | `OPEN` | Sanjay | `M_C15` | Calibration shortfall (`31` clean, `40` degraded; independence unverified) |
| `BLK-005` | `scientific_finding` | `distribution_shift` | `HIGH` | `OPEN` | Sanjay | `M_C10` | Severe Q1/Q2 → Q3 shift; all 17 held-out windows unseen `quarter × chiller` |
| `BLK-006` | `research_blocker` | `data_integrity` | `MEDIUM` | `OPEN` | Sanjay | `M_C25` | 7/96 C04 FMU failures across 5 windows; 3 unpaired excluded |
| `BLK-007` | `research_blocker` | `safety_constraints` | `CRITICAL` | `OPEN` | Prof. T. S. Pradeep Kumar | `M_C10` | Unapproved physical operating-limit temperature constraints |
| `BLK-008` | `research_blocker` | `control_fallback` | `CRITICAL` | `OPEN` | Mukesh | `M_C10` | Unvalidated independent backup/fallback controller |
| `BLK-009` | `research_blocker` | `legal_licensing` | `HIGH` | `UNCONFIRMED` | Sanjay | `M_C20` | Upstream AlphaDataCenterCooling license/redistribution unconfirmed |
| `BLK-010` | `research_blocker` | `literature_comparators` | `MEDIUM` | `PARTIAL` | Sameer | `M_C20` | Literature full-text & `B5`/`B6`/`B7` comparator protocol gaps |
| `BLK-011` | `research_blocker` | `governance` | `CRITICAL` | `PENDING` | Prof. T. S. Pradeep Kumar | `M_C25` | Formal academic mentor sign-off pending |
| `BLK-012` | `research_blocker` | `final_evaluation` | `HIGH` | `PENDING` | Sanjay | `M_C30` | Protected `fresh_reserved` evaluation split pending |
| `BLK-013` | `implementation_defect` | `code_integrity` | `MEDIUM` | `FIXED_IN_CODE` | Sanjay | `M_C08` | Gate A intersection positional alignment & null/dtype risk (remediated & tested) |
| `BLK-014` | `scientific_finding` | `action_support` | `HIGH` | `OPEN` | Sanjay | `M_C08` | Flow-omission radius collapse (-43.4% LOW / -38.8% HIGH) drives 44/248 pure distance vetoes; preserved in C09 |
| `BLK-015` | `scientific_finding` | `empirical_validation` | `HIGH` | `OPEN` | Sameer | `M_C08` | Own-target degradation (+17.5% to +90.7%) & wrong-omission hazard (+0.8059 K); oracle-only recovery |
| `BLK-016` | `scientific_finding` | `empirical_validation` | `HIGH` | `OPEN` | Mukesh | `M_C10` | C09A audit confirmed ARX feedback (signed `Δŷ/Δy` 0.9919/0.9221; `|Δr|` reduction 97.14%/56.32%), heavy-tailed threshold inflation (1.48x wb Q99; CUSUM=289.2), max-target masking, and `median(|r|)` vs MAD (+11–21%). Diagnostic-only M2 hits 256/509 incr. origins (305 triggers: 49 sup / 252 unsup / 4 imp; 5/7 fx) at 45/4,560 clean (0.99%) but misses Mchw |
| `BLK-017` | `scientific_finding` | `simulator_fidelity` | `HIGH` | `OPEN` | Sanjay | `M_C15` | **OPEN — divergence confirmed** (`24/24` eps × 2 bitwise-identical runs, `6,912` steps, `0` warn, `0` OOD): `AB_nominal` `Tcw_returnPipe` wb MAE `2.0287 K` all 6 (`0.5221 K` excl. `CHI05`), max `21.42 K`. Retain `recorded_head` baseline; any future `dynamic_head` transition needs independent revalidation and retraining consideration ([C10A](evidence/C10A.md)) |

## Checkpoint Governance Rule

Every subsequent checkpoint (`C08` onward) must:
1. Review all existing entries in `handoffs/blockers.yaml` relevant to that checkpoint.
2. Record any newly discovered blockers, negative scientific findings, or implementation defects with a unique stable ID.
3. Document any status transition with verifiable supporting repository evidence (never silently close a blocker or fabricate approvals).

## M_C08 · Post-execution scientific review

`REAL_VERIFIED` (`artifacts/c08_real_01` vs `artifacts/c08_real_02`, 32/32 deterministic SHA-256 match, max diff `5.551115123125783e-17 K`, 0 calibration/`fresh_reserved`/excluded CSVs opened). `BLK-003` transitioned `PENDING_C08` → `EXPLORATORY_COMPLETE` (Criterion 5 remains `PARTIAL` — no established numerical threshold). Added `BLK-014` (flow-omission support radius contraction & distance-only vetoes) and `BLK-015` (own-target degradation, oracle-only corruption recovery, and wrong-omission error spike). All remaining entries (`BLK-001`, `BLK-002`, `BLK-004`–`BLK-013`) remain unchanged. Gate A, controller research readiness, and statistical calibration readiness remain **`BLOCKED`**. See [C08](evidence/C08.md).

## C09 · Pre-review software verification

C09 monitor and hypothesis manager ([evidence](evidence/C09.md), [Gate B checklist](gate_B_checklist.md)) completed synthetic validation (`artifacts/c09_synthetic_01` vs `02`, `11/11` files identical) preserving `BLK-001`–`BLK-015`. Added `BLK-016` (out-of-support `DIAGNOSTIC_ONLY` classification under conservative exclusion + pending real-data Mac audit). Gate A, controller readiness, and calibration readiness remain **`BLOCKED`**.

Real development replay matched on 11 outputs. H0 alarmed at 65/4,560 clean origins. All eight hypotheses remained retained. Support abstention stayed at 2,238/4,560. BLK-016 stays open pending active-event review.

## C10 · Calibration feasibility

[Offline API and evidence](evidence/C10.md). BLK-004 remains open. Nine clean source windows yield rank ten. No degraded calibration windows are available. Sparse groups abstain. The synthetic arithmetic checks establish no empirical coverage.

## C11 · Synthetic common-action review

All 17 prior dispositions are unchanged. BLK-001/002 still limit support. BLK-004 rules out empirical bounds, BLK-007 leaves limits unapproved and BLK-008 leaves independent fallback unresolved. BLK-017 remains OPEN because dynamic hydraulic divergence persists. [Synthetic equivalence](evidence/C11.md) resolves no empirical blocker. No new defect established.

## C12 · Forecast-to-decision contract review

All 17 prior blocker dispositions (`BLK-001`–`BLK-017`) remain unchanged under `SYNTHETIC_ONLY` contract validation ([C12 evidence](evidence/C12.md)). Sparse 9-window fallback remains blocked (`100%` `ABSTAIN` / `CALIBRATION_BLOCKED`), `control_authorized` remains `false`, `recorded_head` stays frozen (`BLK-017` `OPEN`), and `C09A M2` remains `DIAGNOSTIC_ONLY`. Gate A, empirical calibration, and controller readiness remain **`BLOCKED`**; Gate B and final evaluation remain **`PENDING`**.

## C13 · Synthetic backup review

[Shadow replay](evidence/C13.md) leaves BLK-001 through BLK-017 unchanged.
BLK-008 remains open. Recorded schedule continuity cannot establish safe
recovery. Local C12 runs reproduced each other, with unexplained C08 bank
and aggregate freeze hash differences from the C12 handoff.

## C14 · Conventional comparator review

[Matched synthetic replay](evidence/C14.md) leaves BLK-001 through BLK-017
unchanged. B4's pooled intervals cannot fit the synthetic condenser boxes.
B1 and B3 coincided on clean synthetic tuning episodes. Neither observation
resolves empirical calibration, limits, independent fallback or model drift.

## C15 & `M_C15` · Strong/equivalence comparators & calibration milestone

[C15 evidence](evidence/C15.md) and [baseline catalog](baselines.md) verify all nine matched synthetic policies (`B0`–`B7` + `Proposed`, `59,280` decisions, `0` `B6` vs `Proposed` mismatches). `M_C15` calibration review leaves `BLK-001`–`BLK-017` unchanged: `BLK-004` (`9/40` clean, `0/40` degraded real calibration deficit, non-exchangeable Q3 shift) and `BLK-017` (`recorded_head` divergence) stay **`OPEN`**. Both pooled comparators (`B4`, `B7`) abstain throughout; `B5` stays **`PENDING`** mentor review of literature adaptation. Gate A, empirical calibration, approved fallback, and controller readiness remain **`BLOCKED`**.
