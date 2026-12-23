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
| `BLK-003` | `research_blocker` | `empirical_validation` | `MEDIUM` | `PENDING_C08` | Sameer | `M_C08` | Omit-one empirical feasibility pending C08 (Criterion 5 = `PARTIAL`) |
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

## Checkpoint Governance Rule

Every subsequent checkpoint (`C08` onward) must:
1. Review all existing entries in `handoffs/blockers.yaml` relevant to that checkpoint.
2. Record any newly discovered blockers, negative scientific findings, or implementation defects with a unique stable ID.
3. Document any status transition with verifiable supporting repository evidence (never silently close a blocker or fabricate approvals).

## M_C08 · Preliminary review

PENDING_SANJAY_LOCAL_EXECUTION. All thirteen statuses unchanged. Recheck BLK-001 and BLK-002 with per-feature violations and distance vetoes, BLK-003 with matched healthy and corrupted omission results and BLK-005 with per-window persistence comparisons. Retain BLK-013 alignment safeguards. No new verified finding or implementation defect. See [C08](evidence/C08.md).
