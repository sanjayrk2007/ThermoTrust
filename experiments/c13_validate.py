"""Run a deterministic shadow clock against verified C12 synthetic examples."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import yaml

from experiments.c12_verify import verify
from recovery.fallback import RecordedSchedule
from recovery.gate import Decision, TIER
from experiments.generate import SyntheticPlantAdapter, SETPOINT_VAR, _build_synthetic_inputs
from recovery.state_machine import Recovery, Timing

FULL = "recommend_both_supported_high"
PARTIAL = "recommend_single_candidate_partial_agreement"
INCOMPLETE = "partial_missing_prediction_evidence_incomplete"
STEP_SECONDS = 300


def read_examples(run):
    prior = yaml.safe_load(Path("handoffs/C12.yaml").read_text())
    for group in ("tracked_sha256", "predecessor_sha256"):
        for name, expected in prior[group].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"C12 source drift: {name}")
    checks = verify(run)
    freeze = json.loads((run / "model_freeze_manifest.json").read_text())
    if freeze["seed"] != 42 or freeze["evidence_tier"] != TIER:
        raise ValueError("Expected synthetic seed 42")
    actual = {
        "freeze_manifest_sha256": freeze["freeze_manifest_sha256"],
        "c08_bank_manifest_sha256": freeze["c08_bank"]["manifest_sha256"],
        "c09_rules_sha256": freeze["c09_monitor"]["rules_sha256"],
        "c05_split_logical_sha256": freeze["c05_split"]["logical_sha256"],
        "c05_split_physical_sha256": freeze["c05_split"]["physical_sha256"],
    }
    drift = sorted(k for k, v in prior["frozen_manifest"].items() if actual.get(k) != v)
    if set(drift) - {"freeze_manifest_sha256", "c08_bank_manifest_sha256"}:
        raise ValueError(f"Split or rules drift: {drift}")
    raw = (run / "gate_input_examples.json").read_bytes()
    if drift and hashlib.sha256(raw).hexdigest() != (
        "ecb1ab85791a980e364d65cb20bbf02b28ac929308d868f3bf7eb0420daf68a9"
    ):
        raise ValueError("Unreviewed C12 fixture drift")
    examples = json.loads(raw)["examples"]
    gates = {name: Decision(**item["gate_output"]) for name, item in examples.items()}
    if len(gates) != 9:
        raise ValueError("Expected all nine C12 examples")
    for name, gate in gates.items():
        expected = {FULL: "FULL", PARTIAL: "PARTIAL", INCOMPLETE: "INCOMPLETE"}.get(name, "ABSTAIN")
        if (Recovery().step(gate).reason != expected or gate.control_authorized is not False
                or gate.evidence_tier != TIER):
            raise ValueError(f"Unexpected C12 example: {name}")
    return gates, dict(verified_files=checks["verified_files"], hashes=actual,
                       handoff_mismatches=drift, examples_sha256=hashlib.sha256(raw).hexdigest())


def replay(gates, events, schedule, timing=Timing()):
    """Advance one synthetic schedule sample per tick, even during escalation."""
    if len(events) != len(schedule.values_k):
        raise ValueError("Schedule and episode length differ")
    machine = Recovery(timing)
    rows = []
    controls = {i * STEP_SECONDS: {SETPOINT_VAR: schedule.at(i)} for i in range(len(events))}
    with SyntheticPlantAdapter(actions_by_time=controls) as plant:
        plant.reset(start_time=0)
        for i, event in enumerate(events):
            gate = None if event == "missing" else gates[FULL if event == "timeout" else event]
            result = machine.step(gate, timed_out=event == "timeout")
            start = plant.observe()["time_s"]
            plant.step(action=None)
            obs = plant.observe()
            if start != i * STEP_SECONDS or obs["time_s"] != start + STEP_SECONDS:
                raise RuntimeError("Synthetic clock discontinuity")
            rows.append(dict(step=i, start_s=start, end_s=obs["time_s"],
                             event=event, recorded_k=schedule.at(i), override_k=None,
                             return_k=obs["Tcw_returnPipe"], supply_k=obs["Tchw_supply"],
                             gate_reasons=list(gate.abstention_reason_codes) if gate else [],
                             **asdict(result)))
    return rows


def run_shadow(run, out):
    gates, provenance = read_examples(run)
    # Interrupt both persistence stages and finish with a censored failure.
    prefix = [FULL, PARTIAL, FULL, FULL, "missing"] + [FULL] * 3 + ["timeout"]
    prefix += [FULL] * 5 + [PARTIAL, FULL, FULL] + sorted(gates)
    events = prefix + [FULL] * (287 - len(prefix)) + ["missing"]
    controls, _ = _build_synthetic_inputs(0, len(events), seed=42)
    schedule = RecordedSchedule(tuple(controls[i * STEP_SECONDS][SETPOINT_VAR]
                                      for i in range(len(events))))
    rows = replay(gates, events, schedule)
    alerts = [r for r in rows if r["alert"]]
    if (len(rows) != 288 or rows[-1]["end_s"] != 86400
            or any(r["control_authorized"] or r["override_k"] is not None for r in rows)
            or any(not r["backup"] for r in alerts)):
        raise ValueError("Shadow replay invariant failed")
    report = dict(checkpoint="C13", evidence_tier=TIER, control_authorized=False,
                  predecessor=provenance, timing=asdict(Timing()), steps=len(rows),
                  elapsed_s=rows[-1]["end_s"], alerts=len(alerts),
                  backup_steps=sum(r["backup"] for r in rows),
                  modes=dict(Counter(r["mode"] for r in rows)),
                  ended_escalated=rows[-1]["backup"], gate_a="BLOCKED")
    out.mkdir(parents=True, exist_ok=False)
    for filename, data in (("trace", rows), ("alerts", alerts), ("summary", report)):
        (out / f"{filename}.json").write_text(json.dumps(data, sort_keys=True, indent=2,
                                                         allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--c12", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_shadow(args.c12, args.out), sort_keys=True))
