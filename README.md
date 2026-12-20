# ThermoTrust

Ambiguity-aware autonomous recovery of data centre chilled-water cooling plants under untrusted sensor telemetry.

## Repository Layout

- `plant/adapter.py` — FMPy FMI 2.0 co-simulation adapter (`AlphaFMUAdapter`) with `reset()`, `observe()`, `step()`, and separate `evaluator_snapshot()`. Verifies SHA-256 checksums of upstream inputs before extracting or loading the FMU.
- `data/alpha_resources.json` — Pinned `AlphaDataCenterCooling` revision, verified FMU schema metadata, communication interval (`300.0 s`), and SHA-256 checksums for required upstream inputs.
- `experiments/c01_smoke.py` — Minimal smoke test: 300 s warm-up followed by three 300 s steps.
- `experiments/c01_pilot.py` — C01 mechanical-mode pilot: 4 fresh-reset episodes × 288 measured steps (2 nominal replays + 2 paired setpoint runs).
- `handoffs/C01.yaml` — Machine-readable checkpoint manifest for C01.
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

## C01 Status Summary

| Check | Status |
|---|---|
| Technical validation (smoke + 4×288 pilot, FMI `0` / `fmi2OK` on all steps) | **PASS** |
| Nominal replay determinism (`nominal_1` vs `nominal_2`, max abs diff across all 86 outputs) | **0.0** (exact match) |
| Second-machine replay (Sameer, slot 02) | **PENDING** |
| Upstream `AlphaDataCenterCooling` reuse/redistribution permission | **UNCONFIRMED** |

See [HANDOFF.md](HANDOFF.md) and [handoffs/C01.yaml](handoffs/C01.yaml) for full timings, signed window responses, and SHA-256 checksums.
