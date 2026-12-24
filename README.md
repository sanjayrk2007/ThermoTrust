# ThermoTrust

Ambiguity-aware autonomous recovery of data centre chilled-water cooling plants under untrusted sensor telemetry.

## Gate A feasibility reassessment (pre-C08)

Run `.venv/bin/python -m experiments.gate_a_feasibility --out artifacts/gate_a_audit_01` to reproduce the 8-hypothesis support audit, common-action intersection (`785/4,560` both, `2,322/4,560` at-least-one), calibration shortfall, temperature sensitivity, and failure accounting under [configs/gate_a_protocol.yaml](configs/gate_a_protocol.yaml). See [paper/gate_A_reassessment.md](paper/gate_A_reassessment.md) and [paper/evidence/gate_A_feasibility.md](paper/evidence/gate_A_feasibility.md). Suite passes **115 tests**. Gate A remains **BLOCKED**; **Route B** recommended for exploratory `C08`.

## C07A supplementary physics-informed audit

Run `.venv/bin/python -m experiments.c07a_physics --out artifacts/c07a_real_01` to compare `M0` (persistence), `M1` (C07 Ridge), `M2a` (+14 physics features), and `M2b` (+4 action interactions) under the predeclared protocol [configs/c07a_physics.yaml](configs/c07a_physics.yaml). Both `M2a` and `M2b` underperform `M1` on Q3 tune MAE and amplify sensor corruption (`2×–3×`); `M3` grey-box is `NOT_FEASIBLE_WITH_CURRENT_OBSERVABLES`. See [C07A evidence](paper/evidence/C07A.md) and [C07A handoff](handoffs/C07A.yaml). Suite passes **96 tests**.

## C07 full-channel action predictor

Run `.venv/bin/python -m experiments.c07_train --out artifacts/c07_real_01` to fit the full-channel (`H0_full`) Ridge/ARX predictor (`models/predictor.py`) strictly on verified C04 `train` data (`26` windows / `52` trajectories) and evaluate on `tune` (`8` windows / `16` trajectories; `0` calibration/`fresh_reserved` CSVs opened). See [C07 evidence](paper/evidence/C07.md) and [C07 handoff](handoffs/C07.yaml). Suite passes **83 tests**. Gate A remains **BLOCKED**, upstream permission **UNCONFIRMED**, and final evaluation **PENDING**.

## C06 baseline, evaluator, quality fixtures and exploratory diagnostics

Run `python -m recovery.nominal --synthetic --out artifacts/c06_premerge/nominal_demo --overwrite` for the deterministic 288-step B0 nominal baseline demo (`recovery/nominal.py`), `python -m experiments.scoring --batch-dir artifacts/c06_premerge/nominal_demo/run_a` for independent offline evaluation (`experiments/scoring.py`), `python -m models.quality_fixtures --verify-manifest` to check [development observation-quality fixtures](data/quality_manifest.yaml), and `python -m experiments.c06_diagnostics --synthetic` (or `--real` locally with verified C04 train/tune artifacts) for exploratory 300 s persistence and temporal-shift diagnostics (`experiments/c06_diagnostics.py`). See [C06 evidence](paper/evidence/C06.md) and [C06 handoff](handoffs/C06.yaml). Suite passes **74 tests**. Real Alpha FMU B0 execution remains pending scope reconciliation; Gate A remains **BLOCKED**, upstream permission **UNCONFIRMED**, and final evaluation **PENDING**.

## C05 development pipeline

Run `python -m experiments.c05_split` to validate [grouped splits](data/splits.yaml), `python -m pytest -q` for regression checks (63 passed), and `python -m experiments.c05_support` for the local multivariate support audit (completed; gitignored `artifacts/c05/support.json`). [Causal features](models/features.py) use observations only. See the [evidence](paper/evidence/C05.md), [support report](paper/evidence/C05_support.md) and [handoff](handoffs/C05.yaml). Severe Q3 shift confirmed (`H0_full` calibration support `16/5,130`); Gate A remains **BLOCKED**, upstream permission **UNCONFIRMED**, and final evaluation **PENDING**.

## Repository Layout

- `plant/adapter.py` — FMPy FMI 2.0 co-simulation adapter (`AlphaFMUAdapter`) with `reset()`, `observe()`, `step()`, and separate `evaluator_snapshot()`. Verifies SHA-256 checksums of upstream inputs before extracting or loading the FMU.
- `data/alpha_resources.json` — Pinned `AlphaDataCenterCooling` revision, verified FMU schema metadata, communication interval (`300.0 s`), and SHA-256 checksums for required upstream inputs.
- `data/sensors.yaml` — C02 runtime channel inventory, independence/correlation audit, and omit-one exclusion rules.
- `models/c02_pilot.py` — Causally aligned ARX/Ridge subset forecasting and per-action/per-subset evaluation (`observations/*.csv` only).
- `experiments/c01_smoke.py` — Minimal smoke test: 300 s warm-up followed by three 300 s steps.
- `experiments/c01_pilot.py` — C01 mechanical-mode pilot: 4 fresh-reset episodes × 288 measured steps (2 nominal replays + 2 paired setpoint runs).
- `experiments/c02_pilot.py` — C02 second-machine C01 replay comparison, energy-balance audit, and disjoint omit-one Ridge forecasts.
- `experiments/generate.py` — C04 deterministic action-varied trajectory generator and support diagnostics (CLI: `--alpha`, `--manifest`, `--out`, `--preflight`, `--dry-run`, `--synthetic`, `--seed`).
- `data/episode_manifest.yaml` — C04 source-window provenance and deterministic episode manifest (historical pilot, excluded from C05 inputs).
- `tests/test_c02.py`, `tests/test_c03.py`, `tests/test_c04.py` — Unit tests for C02–C04 (`42 passed`).
- `handoffs/C01.yaml`, `handoffs/C02.yaml`, `handoffs/C03.yaml`, `handoffs/C04.yaml` — Machine-readable checkpoint manifests.
- `HANDOFF.md` — Human-readable checkpoint handoff and verification instructions for the next owner.
- `upstream/` *(gitignored, local only)* — Local pinned clone of `AlphaDataCenterCooling` (FMU binary and CSV inputs).
- `artifacts/` *(gitignored, local only)* — Local trajectories, private evaluator truth, and runtime logs.

> **Do not commit** `upstream/`, raw trajectories, FMU binaries, or private evaluator outputs (`artifacts/`).

## Environment (C01 Verified)

- **Host / container**: Apple Silicon running Linux x86-64 Docker (`linux/amd64`)
- **Virtual environment**: `.venv-linux` (Python `3.12`)
- **Key pinned packages** (from `requirements.txt`): `FMPy==0.3.26`, `numpy==2.5.5`
- **Pinned upstream source**: `AlphaDataCenterCooling` revision `1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2` (`version.txt`: `0.1.0-dev`)
- **FMU interface**: FMI `2.0` Co-Simulation (`CVODE`, `guid: {d25686e7-542d-4b21-be68-f2c54355ed3e}`, communication interval `300.0 s`, `98` Real + `6` Boolean inputs = `104`, `86` Real outputs). Uses recorded `Head_required` from `Resources/Initialization_actions.csv` (does not load `Resources/mlp.pth`).

## Setup (Linux x86-64 Docker)

1. Place a local clone of `AlphaDataCenterCooling` at `upstream/alpha` and check out the pinned revision:

```bash
git -C upstream/alpha checkout 1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2
```

2. Create/activate the Linux x86-64 virtual environment and install pinned dependencies:

```bash
python3 -m venv .venv-linux
source .venv-linux/bin/activate
python -m pip install -r requirements.txt
```

## Replay Commands

### 1. Smoke Test (warm-up + 3 × 300 s steps)

```bash
python -m experiments.c01_smoke --alpha upstream/alpha
```

### 2. C01 Mechanical-Mode Pilot (4 episodes × 288 × 300 s steps)

```bash
python -m experiments.c01_pilot --alpha upstream/alpha --out artifacts/c01
```

This writes separated clean observations (`artifacts/c01/observations/*.csv`), private evaluator truth (`artifacts/c01/evaluator/*.csv`), and `artifacts/c01/runtime.json`.

### 3. C02 Sensor Inventory, Omit-One Ridge Pilot & Unit Tests

On Windows, clone `upstream/alpha` with `core.autocrlf=false` so CSV/text LF checksums match `data/alpha_resources.json`:

```bash
python -m pytest -q
python -m experiments.c02_pilot --c01-dir artifacts/c01 --alpha upstream/alpha --out artifacts/c02
```

### 4. C04 Deterministic Trajectory Generator & Diagnostics (`IN_PROGRESS`)

```bash
# Preflight manifest + upstream checksum verification + source-window scan (no FMU run)
.venv/bin/python -m experiments.generate --alpha upstream/alpha --manifest data/episode_manifest.yaml --preflight

# Dry-run schedule & overlap validation (no CSVs written)
.venv/bin/python -m experiments.generate --manifest data/episode_manifest.yaml --dry-run --seed 42

# Synthetic software validation on macOS (NOT Alpha FMU evidence)
.venv/bin/python -m experiments.generate --manifest data/episode_manifest.yaml --out artifacts/c04_synthetic --synthetic --seed 42 --overwrite

# Full unit & regression suite (42 passed)
.venv/bin/python -m pytest -q
```

Real Alpha FMU execution inside Linux amd64 Docker additionally requires explicit `--authorize-alpha-dev` because Gate A remains `BLOCKED` and upstream permission remains `UNCONFIRMED`.

## Current Status Summary (C05 development / Gate A `BLOCKED`)

| Check | Status |
|---|---|
| Technical validation (smoke + 4×288 pilot, FMI `0` / `fmi2OK` on all steps) | **PASS** |
| Nominal replay determinism (`nominal_1` vs `nominal_2`, max abs diff across all 86 outputs) | **0.0** (exact match) |
| Second-machine replay (Mukesh covering slot 02 on Windows 11 x64 `win64/CVODE.dll`) | **PASS** (`5.4e-11 K` agreement) |
| Sensor inventory (`data/sensors.yaml`) & omit-one Ridge pilot (`C02`) | **PASS** (exploratory; weak subsets flagged) |
| Gate A (`C03`) | **BLOCKED** (`0/285` Day 9 common actions; flow shift; insufficient calibration) |
| C04 infrastructure, real pilot & pilot reproducibility (`12/12` ep, `3,456` `fmi2OK` steps) | **PASS** (exploratory; `C04` `IN_PROGRESS`) |
| C04 expanded collection (`data/episode_manifest_expanded.yaml`, `89` ok + `7` failed + `0` pending = `96`) | **PARTIAL_AUDITED** (`43` complete pairs / `86` paired / `3` unpaired) |
| C05 grouped development split, regression tests and official support audit | **PASS** (63 tests; `H0_full` cal support `16/5,130`, severe Q3 shift) |
| C04 expanded reproducibility | **NOT_RUN** |
| Upstream `AlphaDataCenterCooling` reuse/redistribution permission | **UNCONFIRMED** (no `LICENSE` file in upstream) |

See [HANDOFF.md](HANDOFF.md), [handoffs/C01.yaml](handoffs/C01.yaml), and [handoffs/C02.yaml](handoffs/C02.yaml) for full timings, signed window responses, forecasting metrics, and SHA-256 checksums.

## C08 · Exploratory forecasting (`REAL_VERIFIED`)

See [post-execution audit](paper/evidence/C08.md) and [handoff](handoffs/C08.yaml). The eight-member M1 bank is verified on real C04 `train`/`tune` (`52`/`16` episodes, `32/32` deterministic SHA-256 match, max diff `5.551115123125783e-17 K`, `0` calibration/`fresh_reserved`/excluded CSVs opened). Note: `requirements.txt` pins the FMPy base stack; C08 additionally requires `matplotlib`, `pandas`, `scipy`, `scikit-learn`, `PyYAML`, and `pytest`. Gate A, controller readiness, and calibration readiness remain **`BLOCKED`**.
