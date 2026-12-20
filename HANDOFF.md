# HANDOFF — C01 (Slot 01, Sanjay)

- **Checkpoint**: `C01` (branch `slot-01-sanjay`, base commit `c0daa24aa19a5c93f1a3762c62c7021a6baff68e`)
- **Owner**: Sanjay (slot 01)
- **Next validator / owner**: Sameer (slot 02)
- **Reviewer**: Mukesh
- **Reference evidence (local, gitignored)**:
  - `artifacts/c01/runtime.json` (`sha256: 941d30bcf7838eba7e975103de7327ddc1f5eef4db4673c3c10edc716193c2e4`, `5256` bytes)
  - `artifacts/c01-console.log` (`sha256: 2d8f0e6753ad98cda03f66b332a712092189d63a38527d7dcb9d47591df3aa2d`, `716` bytes)

## Status

| Gate / Item | Status |
|---|---|
| Technical validation | **PASS** |
| Second-machine replay | **PENDING** |
| Upstream reuse permission | **UNCONFIRMED** |

## Pinned Upstream Source & Environment

- **Source**: `AlphaDataCenterCooling` (kept local at `upstream/alpha`, gitignored)
- **Commit revision**: `1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2` (`Resources/version.txt`: `0.1.0-dev`)
- **FMU**: `Resources/AlphaDataCenterCooling_FMU.fmu` (FMI `2.0` Co-Simulation, `CVODE`, `guid: {d25686e7-542d-4b21-be68-f2c54355ed3e}`, Dymola 2023)
- **Communication interval**: `300.0 s`
- **Inputs / outputs verified from `modelDescription.xml`**:
  - `104` inputs (`98` `Real` + `6` `Boolean`: `CHI01`–`CHI06`)
  - `86` outputs (all `Real`)
  - Recorded `Head_required` (`m`) is read directly from `Resources/Initialization_actions.csv`; `Resources/mlp.pth` is not loaded.
- **Required upstream input SHA-256 checksums** (verified automatically before loading the FMU via `data/alpha_resources.json`):
  - `Resources/AlphaDataCenterCooling_FMU.fmu`: `55c7723db514fea0b53566c67ca4f03d1ff3214b9808b97e5857e16de6302554` (`4105919` bytes)
  - `Resources/Disturbance.csv`: `eda64a88a438a87ff066298195dca5855a9753b236b7fe61d91c9ab5775ed657` (`3442276` bytes)
  - `Resources/Initialization_actions.csv`: `0e31afc1acb42b4c1be5bbc3ec9f52c4e869df76d929478f1f855f22d2df0e09` (`28906749` bytes)
  - `Resources/Initialization_observation0.csv`: `b660389ce3fb19645599d04ad608dc61295f1d5272df13c4549810eb315e1d28` (`2901` bytes)
  - `Resources/version.txt`: `2331cc1987805a98637d944798d0733fa654e8d64093e1f17fc56d18ba9b4034` (`9` bytes)
- **Execution environment**:
  - Apple Silicon host running Linux x86-64 Docker (`linux/amd64`)
  - Virtual environment: `.venv-linux` (Python `3.12`)
  - Key packages (`requirements.txt`): `FMPy==0.3.26`, `numpy==2.5.5`

## Exact Setup & Replay Commands

```bash
# 1. Place the pinned AlphaDataCenterCooling clone locally (do NOT commit upstream/)
git -C upstream/alpha checkout 1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2

# 2. Set up the Linux x86-64 Python environment
python3 -m venv .venv-linux
source .venv-linux/bin/activate
python -m pip install -r requirements.txt

# 3. Minimal smoke test (300 s warm-up + 3 x 300 s steps)
python -m experiments.c01_smoke --alpha upstream/alpha

# 4. Full C01 pilot (4 fresh-reset episodes x 288 x 300 s steps)
python -m experiments.c01_pilot --alpha upstream/alpha --out artifacts/c01
```

## Pilot Window Verification

- **Warm-up start**: `2743200.0 s` (`300.0 s` warm-up step to `2743500.0 s`)
- **Measured window**: `2743500.0 s` → `2829900.0 s` (`288` steps × `300.0 s`)
- **Mechanical cooling mode**: `288/288` steps active (`CHI01..CHI06` pattern `"001000"`)
- **Recorded `Tchws_set_CHI` counts (K)**: `285.85`: `1`, `285.95`: `45`, `286.05`: `139`, `286.15`: `88`, `286.25`: `14`, `286.35`: `1`
- Both pilot setpoints (`285.95 K` and `286.15 K`) are present in the source window.
- Override windows (0-based, inclusive):
  - Window A: steps `60–89` (`30` steps)
  - Window B: steps `144–173` (`30` steps)

## Episode Timings & FMI Statuses

Total wall-clock time: **`41.126441 s`** (across all 4 episodes with fresh `reset()` + `300 s` warm-up each).

| Episode | Warm-up (s) | Steps run (s) | Total (s) | Mean/step (s) | Warm-up FMI status | Step FMI statuses | All OK |
|---|---:|---:|---:|---:|---|---|---|
| `nominal_1` | `0.432701` | `9.658855` | `10.091555` | `0.033538` | `0` (`fmi2OK`) | `{0: 288}` | `true` |
| `nominal_2` | `0.262771` | `9.748881` | `10.011652` | `0.03385` | `0` (`fmi2OK`) | `{0: 288}` | `true` |
| `pair_low_high` | `0.261815` | `9.712465` | `9.974279` | `0.033724` | `0` (`fmi2OK`) | `{0: 288}` | `true` |
| `pair_high_low` | `0.262409` | `9.671645` | `9.934054` | `0.033582` | `0` (`fmi2OK`) | `{0: 288}` | `true` |

Console log (`artifacts/c01-console.log`) confirms all 4 warm-ups and all `1152` measured steps (`4 × 288`) returned `fmi2OK` (`0`).

## Nominal Replay Difference (`nominal_1` vs `nominal_2`)

- `Tchw_supply_max_abs_diff_k`: **`0.0`**
- `Tchw_supply_mean_abs_diff_k`: **`0.0`**
- `raw_outputs_max_abs_diff` (all `86` raw outputs): **`0.0`**
- `exact_match`: **`true`**

## Paired Setpoint Response (`Tchw_supply`, K)

In `experiments/c01_pilot.py` (`_window_response`), the subtraction order is explicitly:

```python
diffs_hl_minus_lh = [b - a for a, b in zip(lh, hl)]  # pair_high_low - pair_low_high
```

| Window (0-based, inclusive) | `pair_low_high` setpoint | `pair_high_low` setpoint | Mean `pair_low_high` (K) | Mean `pair_high_low` (K) | Signed mean diff (`pair_high_low - pair_low_high`, K) | Max abs diff (K) | Final step diff (`high_low - low_high`, K) |
|---|---|---|---:|---:|---:|---:|---:|
| Window A (`60–89`) | `285.95 K` | `286.15 K` | `285.9500455171434` | `286.1500440628122` | **`+0.1999985456687644`** | `0.19999860259576963` | `+0.1999985403421647` |
| Window B (`144–173`) | `286.15 K` | `285.95 K` | `286.1500442209581` | `285.9500456813851` | **`-0.19999853957299177`** | `0.19999858322705677` | `-0.19999854245452298` |

Overall across all 288 steps: `overall_max_abs_diff_k = 0.19999860259576963`, `overall_mean_abs_diff_k = 0.041666465418972995`.

## Output Artifact Checksums (`artifacts/c01/`, local & gitignored)

| Relative path | Size (bytes) | SHA-256 |
|---|---:|---|
| `observations/nominal_1.csv` | `43392` | `4723ba329bff1181b98a6725a143a9babea7702b240ac801a3dbd7e75cec840b` |
| `evaluator/nominal_1.csv` | `419091` | `d05d45c7364264da71ac282758f19764ad7e919d909dd0f65b3b173f2f0163af` |
| `observations/nominal_2.csv` | `43392` | `4723ba329bff1181b98a6725a143a9babea7702b240ac801a3dbd7e75cec840b` |
| `evaluator/nominal_2.csv` | `419091` | `d05d45c7364264da71ac282758f19764ad7e919d909dd0f65b3b173f2f0163af` |
| `observations/pair_low_high.csv` | `43413` | `4fee5572ba48fe5ced4a83ebb36340b9d593c0cc182a804ddf4d5be61d4533dd` |
| `evaluator/pair_low_high.csv` | `418937` | `44005ebf3795a4e5e0fb940b5bc7ceb1a57ae773101e1d31601ae13f29cf33cb` |
| `observations/pair_high_low.csv` | `43381` | `a484646cdf596fdf7694afa54b9f9cb15b1440b05bd75e0f02b2e29d3201167b` |
| `evaluator/pair_high_low.csv` | `418740` | `68c495def052665a0886bc3cf131985f1edbc8b9af16cf93206c925489a3ecbc` |

Note: `observations/nominal_1.csv` and `observations/nominal_2.csv` have identical SHA-256 digests, as do `evaluator/nominal_1.csv` and `evaluator/nominal_2.csv`.

## Instructions for Sameer (Slot 02 — Local Regeneration & Second-Machine Replay)

1. Pull the merged C01 commit on a Linux x86-64 environment (native or Docker).
2. Obtain `AlphaDataCenterCooling` independently, place it at `upstream/alpha` (gitignored), and check out `1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2`.
3. Create `.venv-linux` and install `requirements.txt`.
4. Run the smoke test and pilot:
   ```bash
   python -m experiments.c01_smoke --alpha upstream/alpha
   python -m experiments.c01_pilot --alpha upstream/alpha --out artifacts/c01
   ```
   `AlphaFMUAdapter` automatically verifies all 5 SHA-256 hashes in `data/alpha_resources.json` before extracting or loading the FMU.
5. Compare your regenerated `artifacts/c01/runtime.json` and `artifacts_sha256` against the table above (record numerical tolerance if minor cross-CPU floating-point differences appear; do **not** commit `upstream/` or `artifacts/`).
6. Proceed with C02 sensor inventory and early omit-one forecasting using the clean `observations/*.csv` files only (keep `evaluator/*.csv` strictly out of runtime/model inputs).

## Known Limitations & Open Items

- **Second-machine replay**: `PENDING` (to be executed by Sameer on a second machine for Gate A criterion 1).
- **Upstream reuse/redistribution permission**: `UNCONFIRMED` (keep `upstream/alpha`, FMU binary, raw trajectories, and private evaluator outputs local and out of Git).
- **Observation/evaluator separation**: Runtime controllers and C02 models consume only `observe()` / `observations/*.csv`; `evaluator_snapshot()` / `evaluator/*.csv` are evaluator-only.
- **Note on `.gitgnore`**: An existing untracked typo file `.gitgnore` is present locally alongside `.gitignore`; keep `.gitignore` authoritative and do not commit `upstream/` or `artifacts/`.
