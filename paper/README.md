# PaperOrchestra Evidence Guide (`paper/`)

This directory holds tracked, lightweight research documentation and run-level evidence summaries for **ThermoTrust**. It contains **no** raw trajectories, FMU binaries, upstream clones, or private evaluator CSVs.

## Directory Layout

- `paper/raw_materials/idea_sparse.md` — Research question, proposed method, assumptions, and current implementation status.
- `paper/raw_materials/experimental_log.md` — Concise chronological log of checkpoint results, status gates, and limits.
- `paper/evidence/C01.md` — Detailed evidence record for checkpoint `C01` (**exploratory**).
- `paper/evidence/run_note_template.md` — Reusable template for checkpoint owners adding `C02`, `C03`, etc.

## Rules for Maintaining Paper Evidence

1. **Gitignore boundary**: Keep `upstream/`, `artifacts/`, and virtual environments strictly gitignored in `.gitignore`. Never commit raw simulation trajectories, FMU binaries, console dumps, or `evaluator/*.csv` files.
2. **Observation/evaluator separation**: Clearly state in every evidence record that controllers and forecasting models consume only `observe()` / `observations/*.csv`, never `evaluator_snapshot()` / `evaluator/*.csv`.
3. **Label evidence maturity explicitly**: Mark initial single-machine or harness runs as **exploratory**. Do not upgrade a claim until independent replay passes and gate criteria are met.
4. **Track gate statuses faithfully**:
   - Record **independent second-machine replay** as `PENDING` until a second owner executes it and records matching checksums or documented tolerances.
   - Record **upstream reuse permission** as `UNCONFIRMED` until licensing/redistribution terms for `AlphaDataCenterCooling` are explicitly confirmed.
5. **Verify checksums before reporting**: When local artifacts exist, verify SHA-256 digests and byte sizes against `HANDOFF.md` and `handoffs/<Cxx>.yaml` (for example, `shasum -a 256 <files>` and `wc -c <files>`) and explicitly note which files were verified vs. unavailable locally.
6. **Keep evidence tied to exact commands**: Every new `paper/evidence/<Cxx>.md` (copied from `run_note_template.md`) must include the branch/commit, pinned inputs, exact replay commands, explicit sign/unit conventions for metrics, and outstanding checks.
7. **Sync with handoffs**: Update `paper/raw_materials/experimental_log.md` and `paper/raw_materials/idea_sparse.md` whenever a new checkpoint lands or a gate status changes.

## Current Snapshot

| Item | Status |
|---|---|
| `C01` evidence tier | **Exploratory** |
| Local `C01` artifact verification (`runtime.json`, `c01-console.log`, 8 CSVs) | **PASS** (matched `HANDOFF.md` & `handoffs/C01.yaml`) |
| Independent second-machine replay | **PENDING** (Sameer, slot 02) |
| Upstream reuse permission | **UNCONFIRMED** |
| V3.1 handbook | Not present in repository; reconcile when available |
