# Gate B Verification Checklist (`C09` — Consistency Monitor & Hypothesis Manager)

- **Checkpoint / Branch**: `C09` / `slot-02-mukesh`
- **Protocol / Frozen Rules**: [configs/c09.yaml](../configs/c09.yaml) (`sha256: d9a560cfea4eeb2e06255d55d21e07a4cc503032b6fbd9630b79e4a8d1fa89a7`)
- **Governance Snapshot**:
  - **Gate A**: **`BLOCKED`**
  - **Controller readiness**: **`BLOCKED`**
  - **Calibration readiness**: **`BLOCKED`**
  - **Upstream reuse permission**: **`UNCONFIRMED`**
  - **Final evaluation (`fresh_reserved`)**: **`PENDING`**
  - **Reviewer Sign-Off**: **`PENDING`** *(Sanjay review + real Mac execution required before any sign-off)*

| Gate B Item | Criterion | Software / Synthetic Status | Real-Data Status (`c08_real_01`) | Blocking Dependency / Note |
|---|---|---|---|---|
| **B1. Full & Subset Predictors** | Preserve all 8 frozen C08 hypotheses (`H0_full` + 7 `H_omit_*`, Ridge `alpha=0.1`, 300 s horizon, `{285.95, 286.15} K`, 3 temp targets) without retraining real bank | **PASS (synthetic)** | `PENDING_SANJAY_LOCAL_EXECUTION` | Verified static C08 reproduction required first (`low=2,312, high=795, both=785, any=2,322, neither=2,238`) |
| **B2. Causal Alignment & Future Invariance** | Compare `y_obs(t)` strictly against forecast issued at `t-300 s` under actual logged command; pending/unavailable on startup/gaps/mismatch; zero future sensitivity | **PASS** | `PENDING_SANJAY_LOCAL_EXECUTION` | Verified in `tests/test_c09.py` & causal `pre_event == clean` across all 10 C06 fixtures |
| **B3. Suspect-Channel & Observable-Only Invariance** | Hypothesis `H_omit_s` excludes sensor `s`, lags, masks, target residuals `t=s`, and physics checks involving `s`; zero evaluator/fixture/oracle leakage | **PASS** | `PENDING_SANJAY_LOCAL_EXECUTION` | Verified bit-for-bit across all 7 `H_omit_*` under `+250 K`, `NaN`, and `_valid=0` |
| **B4. Quality & Thermal Consistency Rules** | Rules/thresholds derived strictly from grouped OOF `train` residuals (`5` source-window folds), hashed prior to tune reporting; physics checks unvalidated -> diagnostic-only | **PASS (synthetic)** | `PENDING_SANJAY_LOCAL_EXECUTION` | Synthetic `rules_sha256: 41a6d184a3f3fbcf8def00ef0952f021a290fc8fb8ad7ad30a16c3aaf1e88ce7`; missingness never disproves `H0` |
| **B5. Support Separation & Fail-Closed Intersections** | Explicit 4 plausibility states (`PLAUSIBLE_SUPPORTED`, `PLAUSIBLE_UNSUPPORTED`, `UNCERTAIN`, `INCOMPATIBLE`), fail-closed unknown support, empty retained intersection abstains | **PASS** | `PENDING_SANJAY_LOCAL_EXECUTION` | Preserves `H_omit_VolumeFlowRate_cw` (`BLK-014`) without dropping hypotheses to inflate availability |
| **B6. Clean False Alarms & Offline True-Hypothesis Retention** | Track numerators/denominators for clean alarms, `H0` false exclusions, true-hypothesis retention, and episode-level erroneous exclusion (`10` C06 fixtures) | **PASS (synthetic)** | `PENDING_SANJAY_LOCAL_EXECUTION` | Synthetic clean train/tune false-alarm & false-exclusion `0%`; 10/10 fixture post-onset true retention `100%` |
| **B7. Determinism & Independent Log Reconstruction** | Two independent executions match bitwise across JSON/CSV/SVG artifacts (excluding `runtime.json`); statuses & counts independently reconstructed from CSV logs | **PASS (synthetic)** | `PENDING_SANJAY_LOCAL_EXECUTION` | `experiments.c09_verify`: `reproducible: true`, `11` compared files, `0` mismatches |

**Sign-off Rule**: Sign-off remains **`PENDING`** until Sanjay executes `python -m experiments.c09_monitor --bank artifacts/c08_real_01 --out artifacts/c09_real_01`, `artifacts/c09_real_02`, and `python -m experiments.c09_verify artifacts/c09_real_01 artifacts/c09_real_02` locally against verified C04/C08 real artifacts and explicitly approves this checklist.
