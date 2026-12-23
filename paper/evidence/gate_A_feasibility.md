# Evidence Record — Gate A Computational Feasibility Audit

- **Protocol**: [configs/gate_a_protocol.yaml](../../configs/gate_a_protocol.yaml) (`sha256: d1331d74b3a3e6035c7ce553c1c695f110ae23ce71c34bbd5579446a635a9a3e`)
- **Module / Tests**: [experiments/gate_a_feasibility.py](../../experiments/gate_a_feasibility.py) · [tests/test_gate_a_feasibility.py](../../tests/test_gate_a_feasibility.py) (**115** total pytest passed)
- **Outputs (gitignored)**:
  - `artifacts/gate_a_audit_01/` (`6.5975 s`), `artifacts/gate_a_audit_02/` (`6.5374 s`), and manual terminal rerun `artifacts/gate_a_manual_01/` (`6.5565 s`): all **7 original deterministic artifacts match bitwise by SHA-256**. `audit_manifest.json` and `gate_a_summary.json` differ only in `runtime_s` metadata.
  - `artifacts/gate_a_final_01/` (`6.40 s`) and `artifacts/gate_a_final_02/` (`6.35 s`): all **8 deterministic artifacts** (including `hypothesis_support_per_origin.csv`) match bitwise by SHA-256.
  - *Methodological note*: The independent intersection check reused C05/C07 support utilities while bypassing the new Gate A intersection implementation; reproducibility does not independently validate the underlying support definition.
- **Data access**: `52` train / `16` tune frames (`0` calibration, `0` `fresh_reserved`, `0` excluded CSVs opened).

## 1. Eight-Hypothesis Support Table (Tune, `n = 4,560`, C05 `train`-only joint support)

| Hypothesis | Features | Logged Support | `285.95 K` | `286.15 K` | Both | LOO Gain (Any / Both) |
|---|---:|---:|---:|---:|---:|---:|
| `H0_full` | `65` | `410` (`8.99%`) | `2,384` | `1,060` | `1,060` | `+0 / +0` |
| `H_omit_Tchw_supply` | `56` | `411` (`9.01%`) | `2,411` | `1,056` | `1,056` | `+0 / +0` |
| `H_omit_Tcw_supply` | `56` | `424` (`9.30%`) | `2,413` | `1,104` | `1,085` | `+1 / +0` |
| `H_omit_Tcw_returnPipe` | `56` | `410` (`8.99%`) | `2,386` | `1,059` | `1,059` | `+0 / +0` |
| `H_omit_VolumeFlowRate_cw` | `56` | `380` (`8.33%`) | `2,313` | **`795`** | **`785`** | **`+41 / +251`** |
| `H_omit_Twb_outside` | `56` | `418` (`9.17%`) | `2,384` | `1,060` | `1,060` | `+0 / +0` |
| `H_omit_Mchw` | `56` | `776` (`17.02%`) | `2,383` | `1,059` | `1,059` | `+0 / +0` |
| `H_omit_Tchw_r` | `56` | `785` (`17.21%`) | `3,270` | `3,144` | `3,144` | `+0 / +0` |

- **`H0_full` reproduces C07 identically** (`410`, `2,384`, `1,060`, `1,060`).
- **Conservative 8-hypothesis intersection `A_common(x)`** (exploratory feature-space support on tuning population, **not** operational safety or calibrated feasibility):
  - `H0` at-least-one support: `2,384/4,560` (`52.28%`); 8-hypothesis at-least-one: **`2,322/4,560` (`50.92%`)** — reduction of `62` origins (`1.36 pp`), retention `2,322/2,384 = 97.40%`.
  - `H0` both-candidate support: `1,060/4,560`; 8-hypothesis both-candidate: **`785/4,560` (`17.21%`)**, `6/8` windows.
  - `common_low`: `2,312/4,560` · `common_high`: `795/4,560` · `low_only`: `1,527/4,560` · `high_only`: `10/4,560` · `exactly_one`: `1,537/4,560` · `neither`: `2,238/4,560` (`49.08%`).
  - Two tuning windows have **zero common support**: `exp_chi3_17863500` and `exp_chi5_17172300` (`0/570` each).
  - Dominant unique vetoer: `H_omit_VolumeFlowRate_cw` (diagnostic LOO gain: `+41` at-least-one, `+251` both). **Do not remove this hypothesis to inflate availability.**
  - Exported separately to gitignored `hypothesis_support_per_origin.csv` (`4,560` unique origins, `16` explicit boolean support columns, zero missing values).

## 2. Calibration Feasibility (`coverage = 0.95`, `min = 40` independent windows/group)

- Clean calibration pool (metadata only): `9` source windows → **shortfall = `31` windows**.
- Degraded calibration pool: `0` episodes → **shortfall = `40` windows**.
- Empirical conformal rank `k = ceil((n + 1) * 0.95)`:
  - `n=9 → k=10` (infeasible), `n=15 → k=16` (infeasible), `n=18 → k=19` (infeasible)
  - `n=19 → k=19`, `n=20 → k=20`, `n=30 → k=30`, `n=40 → k=39`, `n=50 → k=49`, `n=80 → k=77` (finite only **if** exchangeability/independence holds).
- Historical C04 pool estimates: `131` single-active + `33` multi-active = `164` constant-pattern windows (`71` max mutually non-overlapping single-active).

## 3. Temperature Sensitivity & Failure Accounting

| Scenario (`Tcw_returnPipe`) | Train Exceedance | Tune Exceedance | Nominal Dev Exceedance |
|---|---:|---:|---:|
| S1 `30 °C` (sensitivity only) | `85.62%` (max `+11.16 K`) | `43.36%` (max `+4.94 K`) | `74.61%` |
| S2 `33 °C` (sensitivity only) | `54.33%` (max `+8.16 K`) | `5.86%` (max `+1.94 K`) | `41.17%` |
| S3 `35 °C` (sensitivity only) | `17.94%` (max `+6.16 K`) | `0.00%` | `12.51%` |
| S4 `37 °C` (sensitivity only) | `1.86%` (max `+4.16 K`) | `0.00%` | `1.33%` |

- **C04 failure accounting**: `96` planned = `89` completed (`86` paired = `43` pairs + `3` unpaired) + `7` failed across `5` windows (`2` both-failed, `2` nominal-only, `1` seeded-only), `0` pending, `0` excluded CSVs opened.
