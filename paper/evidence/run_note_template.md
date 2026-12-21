# Evidence Record — `<Cxx>` (`<exploratory | confirmatory>`)

- **Checkpoint**: `<Cxx>`
- **Evidence tier**: `<exploratory | confirmatory>`
- **Branch / Base commit**: `<branch>` (base `<commit-sha>`)
- **Owner**: `<name>` (slot `<NN>`)
- **Next validator / owner**: `<name>` (slot `<NN>`)
- **Reviewer**: `<name>`
- **Canonical sources**: `HANDOFF.md`, `handoffs/<Cxx>.yaml`

## Gate Status

| Gate / Check | Status |
|---|---|
| Technical validation | `<PASS | FAIL | PENDING>` |
| Local artifact checksum verification | `<PASS | FAIL | NOT RUN>` |
| Independent second-machine replay | `<PASS | PENDING | N/A>` |
| Upstream reuse/redistribution permission | `<CONFIRMED | UNCONFIRMED>` |

## Environment & Pinned Inputs

- **Host / runtime**: `<OS, CPU arch, container>`
- **Virtual environment / Python**: `<venv>`, `<Python version>`
- **Key package versions**: `<pkg==version, ...>`
- **Upstream source / revision**: `<repo>@<commit-sha>` (local & gitignored? `<yes/no>`)
- **Random seeds / config manifest**: `<seed(s) and config path>`

## Exact Commands

```bash
# Step-by-step commands to reproduce this checkpoint from a clean checkout
```

## Metrics

Summarize quantitative results with explicit units, sign/subtraction conventions, and sample/window definitions.

| Metric | Value | Units / Convention |
|---|---:|---|
| `<metric_name>` | `<value>` | `<units / definition>` |

## Local Artifact Paths & Checksums (Gitignored)

Do **not** commit raw artifacts, upstream binaries, or private evaluator outputs. Record their relative paths, byte sizes, and SHA-256 checksums here.

| Path | Size (bytes) | SHA-256 | Verification |
|---|---:|---|---|
| `artifacts/<cxx>/<file>` | `<bytes>` | `<sha256>` | `<MATCH | MISMATCH | NOT LOCAL>` |

## Known Limits & Observation/Evaluator Separation

- Confirm whether runtime/model code read only `observe()` / `observations/*.csv` (never `evaluator_snapshot()` / `evaluator/*.csv`).
- List regime, window, perturbation, or statistical limitations.

## Outstanding Checks

- [ ] `<follow-up check, replay, or approval>`
