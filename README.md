# ThermoTrust

**Can a data center make a justified cooling decision before it knows which sensor is unreliable?**

Imagine the water returning from a chiller suddenly looks warmer. The plant may be heating up, or a sensor may be drifting. ThermoTrust asks which conclusions still hold when we consider both explanations.

[Results](#what-we-found) · [Run a demo](#run-a-demo) · [Research evidence](paper/README.md) · [Open questions](paper/blocker_registry.md) · [Team handoff](HANDOFF.md)

> **Research status · C09 replay verified.** All eight explanations remained plausible or uncertain on clean tuning data. Gate A is blocked. The project does not operate a cooling plant or certify safe actions.

## How it works

```mermaid
flowchart TD
  A["7 cooling sensor channels<br/>plus the commanded setpoint"] --> B["H0 · Use all channels"]
  A --> C["7 alternatives<br/>Leave out one sensor and its history"]
  B --> D["C08 · Forecast 3 water temperatures<br/>5 minutes ahead"]
  C --> D
  D --> E["Check data support for two setpoints<br/>12.8 °C and 13.0 °C"]
  E --> F["C09 · Which explanations remain plausible?"]
  F -.-> G["Later research · Calibrate uncertainty<br/>and check shared constraints"]
  G -.-> H["Is there a justified option<br/>or should the system abstain?"]
  classDef measured fill:#d6f5ed,stroke:#087e71,color:#103e38
  classDef next fill:#fff1c2,stroke:#be7800,color:#633800
  classDef future fill:#e8eefa,stroke:#65779a,color:#243b63
  class A,B,C,D,E measured
  class F next
  class G,H future
```

Each model makes a forecast under a different assumption about sensor reliability. At C08 we kept all eight assumptions. **Support** means the training data contain sufficiently similar conditions for a candidate setpoint under the frozen statistical checks. A supported candidate still needs uncertainty bounds and operating limits before anyone can judge its safety.

## What we found

Across **4,560 forecast times** in 16 tuning episodes from eight source windows, every model returned a forecast. At nearly half of those times, neither candidate had support across all eight models.

```mermaid
pie showData
  title Setpoints supported across all eight models
  "Both" : 785
  "Only 12.8 °C" : 1527
  "Only 13.0 °C" : 10
  "Neither" : 2238
```

| At a forecast time | Count | Share |
|---|---:|---:|
| Both setpoints supported | 785 | 17.21% |
| Exactly one supported | 1,537 | 33.71% |
| Neither supported | 2,238 | 49.08% |

**Why forecast accuracy alone can mislead.** Leaving out condenser flow raised mean absolute error for condenser return by only **0.96%**. Yet the number of times both setpoints had support fell from **1,060 to 785** when comparing the full model with the flow-omission model. Its statistical distance cutoff shrank. The team is investigating how sensitive this result is to the support method.

### What happens when a temperature sensor is left out?

Mean absolute error in kelvin, lower is better. Persistence repeats the most recent reading and requires access to that sensor.

| Forecast target | Persistence | All sensors | Target sensor omitted |
|---|---:|---:|---:|
| Condenser return | **0.229** | 0.264 | 0.310 |
| Condenser supply | **0.158** | 0.205 | 0.286 |
| Chilled-water supply | 0.108 | **0.057** | 0.109 |

Even with the affected sensor identified offline, omitting it improved condenser-return error in only **4 of 7** intentional tuning corruptions. This small experiment motivates testing how to handle ambiguity. It does not establish a general recovery rate.

[Full C08 results](paper/evidence/C08.md) · [Physics feature comparison](paper/evidence/C07A_diagnostics.md) · [Support analysis](paper/evidence/gate_A_feasibility.md)

## What remains open

- **C09 / C09A — Mukesh.** Consistency monitor and hypothesis manager (`configs/c09.yaml`, `models/monitor.py`, `models/hypotheses.py`) replayed twice. [C09 results](paper/evidence/C09.md) show 65 H0 alarm origins and no clean exclusions across 4,560 origins. Supplementary audit [C09A](paper/evidence/C09A.md) isolates ARX feedback (mean `|Δr|` reduction 97.14% offset / 56.32% frozen; signed `Δŷ/Δy` 0.9919 / 0.9221) and heavy-tailed thresholds; diagnostic-only omit-one cross-prediction (`M2`) reaches 256/509 active incremental origins (305 predictor-level triggers; 5/7 fixtures) at 45/4,560 clean alarms (0.99%). Gate B sign-off **PENDING**.
- **C10 — Sanjay.** [Offline calibration API and feasibility audit](paper/evidence/C10.md) **COMPLETE**; empirical calibration remains **`BLOCKED`** (`ABSTAIN`). The current split has nine clean calibration windows and no degraded ones (plan requires 40 independent episodes per group).
- **C10A — Sanjay.** [Exploratory hydraulic audit](paper/evidence/C10A.md) **COMPLETE** (`24/24` real FMU episodes × 2 bitwise-identical runs, `0` FMI warnings, `0` MLP OOD). **`BLK-017` `OPEN`**: `dynamic_head` diverges sharply from frozen `recorded_head` (`Tcw_returnPipe` wb MAE `2.0287 K` all 6 windows; `0.5221 K` excluding `exp_chi5_6804300`). `recorded_head` stays the frozen baseline; `C11` is **`READY_FOR_SYNTHETIC_IMPLEMENTATION_ONLY`**.
- **C11 — Sameer.** [Common-action screening](paper/evidence/C11.md) uses C09 retention and grouped C10 bounds. Synthetic checks covered 1,016 cases. Empirical screening remains blocked. [C12 handover](handoffs/C11.yaml).
- **C12 — Mukesh.** [Forecast-to-decision contract validation](paper/evidence/C12.md) freezes upstream hashes and checks C08–C11 end-to-end on synthetic tune (`4,560` origins) and C06 fixture (`2,850` origins) replays with separate factual coverage and `100%` abstention on the 9-window blocked comparator. [C13 handover](handoffs/C12.yaml).
- **C13 — Sameer covering Sanjay.** [Shadow fallback and re-entry](paper/evidence/C13.md) exercised 288 synthetic steps with zero overrides. Independent safety fallback remains unapproved.
- **C14 — Sameer.** [Four conventional comparators](paper/evidence/C14.md) replayed 4,560 matched synthetic origins each. B4 abstained throughout. No commands were issued.
- **C15 — Mukesh.** [Strong and equivalence comparators (`B5`–`B7` + `Proposed`)](paper/evidence/C15.md) verified all 9 matched policies across `59,280` synthetic decisions (`B6 == Proposed` with `0` mismatches, pooled `B4`/`B7` `100%` abstention, `B5` mentor literature review `PENDING`; [baseline catalog](paper/baselines.md), [C16 handover](handoffs/C15.yaml)).
- **Control remains blocked.** Operating limits, an independent fallback, and upstream permissions remain unresolved. The 30 °C analysis is exploratory. Two tuning windows lacked common support throughout.

[Gate A reassessment](paper/gate_A_reassessment.md) · [Blocker registry](handoffs/blockers.yaml) · [C08 handoff](handoffs/C08.yaml)

## C11 · Synthetic common-action replay

Use the Python environment below. Run from the repository root with fresh output paths. All recommendations are offline. No FMU or observation CSVs are needed.

```bash
python -m experiments.c11_optimize --synthetic --seed 42 --out artifacts/c11_synthetic_01
python -m experiments.c11_optimize --synthetic --seed 42 --out artifacts/c11_synthetic_02
python -m experiments.c11_verify --run artifacts/c11_synthetic_01 --compare artifacts/c11_synthetic_02
```

## Run a demo

From the repository root, use a fresh Python 3.12 environment. The synthetic demo exercises the software without Alpha FMU files. The base requirements alone do not include every development package.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy scikit-learn matplotlib PyYAML pytest
python -m experiments.c08_train --synthetic --out artifacts/c08_demo_01
python -m experiments.c08_train --synthetic --out artifacts/c08_demo_02
python -m experiments.c08_verify artifacts/c08_demo_01 artifacts/c08_demo_02 --synthetic
```

Use fresh output directories each time. Look for `differences: []` in the JSON and open the eight SVGs in `artifacts/c08_demo_01/figures/`. Synthetic results test repeatability only.

<details>
<summary>Reproduce the C08 simulator-data analysis with existing local artifacts</summary>

Use the original C04 verification report and resumed batch with the approved train/tune observations. Keep the original hashes intact. These files are excluded from Git. The verifier checks C07 and Gate A references. Leave calibration, reserved and excluded observations unopened.

```bash
python -m experiments.c08_train --out artifacts/c08_check_01
python -m experiments.c08_train --out artifacts/c08_check_02
python -m experiments.c08_verify artifacts/c08_check_01 artifacts/c08_check_02
```

The two recorded runs matched on 32 deterministic files. Runtime metadata varies.

</details>

<details>
<summary>Earlier Alpha FMU setup and C01–C04 replay commands</summary>

### Linux x86-64 Docker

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

### 4. C04 Deterministic Trajectory Generator & Diagnostics

```bash
# Preflight manifest + upstream checksum verification + source-window scan (no FMU run)
.venv/bin/python -m experiments.generate --alpha upstream/alpha --manifest data/episode_manifest.yaml --preflight

# Dry-run schedule & overlap validation (no CSVs written)
.venv/bin/python -m experiments.generate --manifest data/episode_manifest.yaml --dry-run --seed 42

# Synthetic software validation on macOS (NOT Alpha FMU evidence)
.venv/bin/python -m experiments.generate --manifest data/episode_manifest.yaml --out artifacts/c04_synthetic --synthetic --seed 42

# Full unit & regression suite
.venv/bin/python -m pytest -q
```

Real Alpha FMU execution inside Linux amd64 Docker additionally requires explicit `--authorize-alpha-dev` because Gate A remains `BLOCKED` and upstream permission remains `UNCONFIRMED`.

</details>

## Explore the repository

| Question | Start here |
|---|---|
| What can each model observe? | [Sensor map](data/sensors.yaml) · [Feature construction](models/features.py) |
| How were data generated and split? | [C04 evidence](paper/evidence/C04.md) · [C05 split](data/splits.yaml) |
| How do we simulate sensor problems? | [Quality fixtures](data/quality_manifest.yaml) |
| How does the predictor bank work? | [Models](models/subsets.py) · [Training](experiments/c08_train.py) · [Verification](experiments/c08_verify.py) |
| How are consistency rules & hypotheses monitored? | [Monitor](models/monitor.py) · [Hypotheses](models/hypotheses.py) · [C09 audit](experiments/c09_monitor.py) · [Gate B](paper/gate_B_checklist.md) |
| Where are the research notes? | [Experimental log](paper/raw_materials/experimental_log.md) · [Paper workspace](paper/README.md) |

