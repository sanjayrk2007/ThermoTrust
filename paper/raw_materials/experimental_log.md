# Experimental Log

## C01 — Exploratory Alpha FMU Replay & Paired Setpoint Pilot

- **Classification**: **Exploratory** (initial harness validation, single machine)
- **Checkpoint / Branch**: `C01` (`slot-01-sanjay`, base `c0daa24aa19a5c93f1a3762c62c7021a6baff68e`, merged as `fb62ece`)
- **Owner / Next Validator / Reviewer**: Sanjay (slot 01) / Sameer (slot 02) / Mukesh
- **Evidence record**: [paper/evidence/C01.md](../evidence/C01.md)

### Status Gates

| Gate | Status |
|---|---|
| Technical validation | **PASS (exploratory)** |
| Independent second-machine replay | **PENDING** |
| Upstream reuse permission | **UNCONFIRMED** |

### Key Results

- **Window**: Warm-up `2743200.0 s` → `2743500.0 s`; measured `2743500.0 s` → `2829900.0 s` (`288` steps × `300.0 s`). Mechanical cooling active `288/288` steps (`CHI01..CHI06` pattern `"001000"`).
- **Solver stability**: All 4 warm-ups and all `1152` measured steps (`4 × 288`) returned `fmi2OK` (`0`). Total wall-clock time: `41.126441 s` (`~0.034 s`/step on Linux x86-64 Docker under Apple Silicon).
- **Nominal replay determinism** (`nominal_1` vs `nominal_2`):
  - `Tchw_supply_max_abs_diff_k`: `0.0`
  - `Tchw_supply_mean_abs_diff_k`: `0.0`
  - `raw_outputs_max_abs_diff` (all `86` raw outputs): `0.0` (`exact_match: true`)
  - Matching SHA-256 digests between `nominal_1` and `nominal_2` for both `observations/*.csv` and `evaluator/*.csv`.
- **Paired setpoint response** (`pair_high_low - pair_low_high`, `Tchw_supply` in K):
  - Window A (steps `60–89`, `286.15 K - 285.95 K`): mean diff `+0.1999985456687644 K`, max abs diff `0.19999860259576963 K`, final step diff `+0.1999985403421647 K`.
  - Window B (steps `144–173`, `285.95 K - 286.15 K`): mean diff `-0.19999853957299177 K`, max abs diff `0.19999858322705677 K`, final step diff `-0.19999854245452298 K`.
  - Overall (`288` steps): max abs diff `0.19999860259576963 K`, mean abs diff `0.041666465418972995 K`.

### Limits & Caveats

- **Exploratory only**: Single-machine validation of the FMU wrapper and deterministic replay; does not evaluate sensor attacks, forecasting models, or recovery controllers.
- **Single operating regime**: Only one chiller pattern (`"001000"`) and one 24-hour window (`288` steps) were tested.
- **Small setpoint perturbation**: Only `±0.20 K` around the nominal setpoint (`285.95 K` vs `286.15 K`) was exercised.
- **Cross-platform replay pending**: Runs were executed under Linux x86-64 Docker (`linux/amd64`) on Apple Silicon; independent replay on a second machine is **PENDING**.
- **Licensing unconfirmed**: `AlphaDataCenterCooling` reuse/redistribution permission is **UNCONFIRMED**; raw upstream files, FMU binary, and output CSVs must remain local and gitignored.
- **No V3.1 handbook in repo**: Check against the V3.1 handbook once available if additional PaperOrchestra fields or conventions are required.
