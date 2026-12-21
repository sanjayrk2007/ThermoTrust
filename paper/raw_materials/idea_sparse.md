# ThermoTrust — Idea Summary (Sparse Draft)

- **Branch**: `docs/paperorchestra-setup` (base `fb62ece`, merged from `slot-01-sanjay`)
- **Latest checkpoint**: `C01` (**exploratory**)
- **Independent replay**: **PENDING** (Sameer, slot 02)
- **Upstream reuse permission**: **UNCONFIRMED** (`AlphaDataCenterCooling`)

> Note: The V3.1 handbook referenced during setup is not present in this repository. All details below are grounded strictly in `README.md`, `HANDOFF.md`, `handoffs/C01.yaml`, `data/alpha_resources.json`, `plant/adapter.py`, `experiments/c01_*.py`, and locally verified `artifacts/c01/` evidence.

## Research Question

How can an autonomous controller safely and reliably recover a data centre chilled-water cooling plant when runtime sensor telemetry may be untrusted or compromised, using only clean runtime observations and without leaking privileged evaluator state into the controller?

## Proposed Method

1. **Separated plant interface (`AlphaFMUAdapter`)**: Wrap the pinned `AlphaDataCenterCooling` FMI 2.0 co-simulation FMU (`CVODE`, `300.0 s` communication interval) behind two strictly separated read paths:
   - `observe()` — exposes only the clean runtime observation subset (`time_s`, `Tchw_supply`, `Tcw_supply`, `Tcw_returnPipe`, `VolumeFlowRate_cw`, `Twb_outside`, `Mchw`, `Tchw_r`).
   - `evaluator_snapshot()` — exposes all `86` raw FMU `Real` outputs and the FMI status strictly for offline verification and evaluation.
2. **Deterministic, hash-verified simulation harness**: Verify SHA-256 checksums of all 5 required upstream inputs (`data/alpha_resources.json`) before extracting or instantiating the FMU, ensuring reproducible baseline replay and traceable counterfactual setpoint sweeps.
3. **Planned next stages (not yet implemented in this repo)**:
   - `C02` (Sameer, slot 02): Reproduce `C01` on a second machine, inventory independent sensor channels, and fit early omit-one Ridge forecasts on disjoint episodes using only `observations/*.csv`.
   - Later ambiguity-aware recovery controllers and fault/attack evaluation remain unimplemented.

## Assumptions

- **Pinned plant model**: `AlphaDataCenterCooling` commit `1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2` (`version.txt`: `0.1.0-dev`), FMI `2.0` Co-Simulation (`guid: {d25686e7-542d-4b21-be68-f2c54355ed3e}`), Dymola 2023.
- **No neural surrogate loaded**: Recorded `Head_required` (`m`) is read directly from `Resources/Initialization_actions.csv`; `Resources/mlp.pth` is not loaded.
- **Fixed communication interval**: `300.0 s` per step, with a `300.0 s` warm-up step preceding the measured window.
- **Mechanical cooling regime**: The C01 pilot window (`2743500.0 s` → `2829900.0 s`, `288` steps) keeps chiller pattern `"001000"` active for all `288/288` steps.
- **Strict observation/evaluator boundary**: Runtime controllers and future forecasting models must consume only `observe()` / `observations/*.csv`, never `evaluator_snapshot()` / `evaluator/*.csv`.
- **Local-only upstream and raw data**: `upstream/` and `artifacts/` remain local and gitignored while upstream reuse/redistribution permission is unconfirmed.

## Current Implementation Status

| Component / Gate | Status | Notes |
|---|---|---|
| `plant/adapter.py` (`AlphaFMUAdapter`) | Implemented | FMI 2.0 Co-Simulation wrapper with SHA-256 input verification and separated `observe()` / `evaluator_snapshot()` |
| `data/alpha_resources.json` | Implemented | Pinned revision, GUID, schema counts (`104` inputs, `86` outputs), and 5 input SHA-256 checksums |
| `experiments/c01_smoke.py` | Implemented | 300 s warm-up + 3 × 300 s smoke test |
| `experiments/c01_pilot.py` | Implemented | 4 fresh-reset episodes × 288 steps (`nominal_1`, `nominal_2`, `pair_low_high`, `pair_high_low`) |
| `C01` technical validation | **PASS (exploratory)** | Single-machine run; `fmi2OK` (`0`) on all 4 warm-ups and all `1152` steps; exact nominal replay match |
| Independent second-machine replay | **PENDING** | Assigned to Sameer (slot 02) |
| Upstream reuse/redistribution permission | **UNCONFIRMED** | Keep `upstream/`, FMU binary, raw trajectories, and evaluator CSVs out of Git |
| Sensor inventory / omit-one forecasting (`C02`) | Not started | Planned for slot 02 using `observations/*.csv` only |
| Ambiguity-aware recovery controller & evaluation | Not started | Pending later checkpoints |
