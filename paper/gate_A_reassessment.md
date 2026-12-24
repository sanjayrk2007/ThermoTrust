# Gate A Scientific Reassessment (Pre-C08)

- **Original historical record preserved**: [paper/gate_A.md](gate_A.md)
- **Protocol**: [configs/gate_a_protocol.yaml](../configs/gate_a_protocol.yaml) (`sha256: d1331d74b3a3e6035c7ce553c1c695f110ae23ce71c34bbd5579446a635a9a3e`)
- **Feasibility evidence**: [paper/evidence/gate_A_feasibility.md](evidence/gate_A_feasibility.md) · [paper/evidence/literature_gap.md](evidence/literature_gap.md)
- **Base commit**: `eb90c8639fd6dba6ff4d015f2f89e8da86e70fa9` (`slot-01-sanjay`)
- **Overall Gate A status**: **`BLOCKED`** (unchanged; mentor sign-off `PENDING`, upstream permission `UNCONFIRMED`, final evaluation `PENDING`).

## Evaluation of All 11 Addendum B Criteria

| # | Criterion | Original Status | Updated Status | Evidence / Remaining Limitation |
|---|---|---|---|---|
| 1 | Two-machine FMU replay | PASS | **PASS** | C01 Linux + C02 Windows x64 matched within `5.5e-11 K` (`paper/evidence/C02.md`). |
| 2 | Full nominal episode | PASS | **PASS** | 288-step deterministic replay verified (`C01`/`C04`/`C06`). |
| 3 | Distinct simulator actions | PASS | **PASS** | `285.95 K` / `286.15 K` paired response verified (`C01`/`C04`). |
| 4 | Informative sensor channels | PASS | **PASS** | Historical PASS preserved (`data/sensors.yaml`, `C02`, `C03`). Separate limitations noted: `Tchw_supply` tracks setpoint; `P_Chillers_sum`, `Ffan_CT*`, and `Tlvg_CT*` are absent from `observe()`. |
| 5 | Omit-one feasibility | BLOCKED | **PARTIAL** | `omit_one_infrastructure: PASS` (`65`/`56` features, zero leakage); `omit_one_empirical_feasibility: PENDING_C08` (matched per-action errors & empirical performance deferred to `C08`). |
| 6 | Common-action feasibility | BLOCKED | **PARTIAL (dev only)** | 8-hyp tune intersection: `785/4,560` both (`17.21%`), `2,322/4,560` at-least-one (`50.92%`), `2/8` windows have `0/570` (`gate_A_feasibility.md`). Not safety/constraint feasibility. |
| 7 | Constraints and fallback | BLOCKED | **BLOCKED** | No approved physical operating limits (S1–S4 are sensitivity scenarios only); no independently validated backup controller (`recovery/nominal.py` is recorded replay only). |
| 8 | Compute budget | PASS | **PASS** | C07 (`12.2 s`), C07A (`16.7 s`), Gate A audit (`6.6 s`) run locally on MacBook Air CPU. |
| 9 | Rights and provenance | UNCONFIRMED | **PENDING_EXTERNAL_CONFIRMATION** | No `LICENSE` in `upstream/alpha` (`1f4a704`); citation requested only. Do not redistribute upstream resources. |
| 10 | Literature gap | PARTIAL | **PARTIAL** | Primary references mapped ([literature_gap.md](evidence/literature_gap.md)); `B5`/`B6`/`B7` comparator roles defined; no first-ever novelty claimed. |
| 11 | Mentor decision | PENDING | **PENDING_EXTERNAL_CONFIRMATION** | Prof. T. S. Pradeep Kumar sign-off required before lifting Gate A. |

## Research Route Comparison & Recommendation

- **Route A (Original full scope — certified coverage, autonomous recovery, optimization)**: **BLOCKED** by calibration shortfall (`9/40` clean, `0/40` degraded; `k=10>9`), unapproved operating limits, no independent backup controller, and unconfirmed upstream license.
- **Route B (Restricted decision-support research — exploratory forecasting, multi-hypothesis comparison, abstention & availability)**: **RECOMMENDED** immediately after `C08` omit-one predictor bank. Preserves the core research question without claiming certified safety, guaranteed coverage, or operational readiness.
- **Route C (Narrow forecasting & reliability study)**: Viable fallback if hypothesis-level comparisons remain inconclusive after `C08`.

## Readiness Verdicts

- **Gate A status**: `BLOCKED`
- **Exploratory development readiness**: `PASS`
- **C08 implementation readiness**: `READY_FOR_EXPLORATORY_IMPLEMENTATION` (using `models.predictor.RidgeActionPredictor`)
- **Controller research readiness**: `BLOCKED` (pending approved limits, fallback, and rights)
- **Statistical calibration readiness**: `BLOCKED` (`13` chronological clean shortfall vs `40`, `40` degraded shortfall; `BLK-004` open)
- **C10A hydraulic audit**: `COMPLETE` (`BLK-017` `OPEN` — divergence confirmed; retain `recorded_head` baseline)
- **C11 readiness**: `READY_FOR_SYNTHETIC_IMPLEMENTATION_ONLY`
