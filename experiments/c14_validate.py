"""Matched synthetic shadow replay. No candidate affects the observation stream."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from experiments.c05_split import checked
from experiments.c08_train import inputs as synthetic_inputs
from experiments.c11_optimize import LIMITS
from experiments.c13_validate import run_shadow
from models.features import TARGETS, histories
from models.monitor import TrainDerivedRules, load_c09_config, run_causal_episode_monitor
from models.report import (build_frozen_support_models, build_model_freeze_manifest,
                           build_synthetic_conformal_banks, load_frozen_c08_bank)
from recovery.baselines import Baseline, FULL, Inputs, POLICIES, load_rules
from recovery.fallback import RecordedSchedule
from recovery.gate import ACTIONS, TIER, load_cost


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_predecessor(root):
    prior = yaml.safe_load(Path("handoffs/C13.yaml").read_text())
    # C14 extracts the shared transition from state_machine.py. Verify its behavior
    # against every C13 output byte including the timing and evidence fields.
    for name, expected in prior["tracked_sha256"].items():
        if name != "recovery/state_machine.py" and digest(Path(name)) != expected:
            raise ValueError(f"C13 source drift: {name}")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "replay"
        summary = run_shadow(root, folder)
        if {f.name: digest(f) for f in folder.iterdir()} != prior["output_sha256"]:
            raise ValueError("C13 replay differs from pinned synthetic handoff")
    return summary["predecessor"]["hashes"]["freeze_manifest_sha256"]


def episode_inputs(frame, spec, models, support, rules, cfg):
    if spec["split"] != "tune" or len(frame) != 288:
        raise ValueError("Expected one complete synthetic tune episode")
    decisions = run_causal_episode_monitor(
        frame, spec, bank=models, support_models=support, rules=rules, cfg=cfg
    )["origin_decisions"]
    if len(decisions) != 285:
        raise ValueError("Unexpected number of origins")
    forecasts = {}
    for a in ACTIONS:
        x = histories(frame.iloc[:-1], np.full(285, a))
        forecasts[a] = models[FULL].predict(x)[list(TARGETS)].to_numpy(dtype=float)
    complete = x.notna().all(axis=1).to_numpy()
    for i, decision in enumerate(decisions):
        rec = decision.per_hypothesis[FULL]
        if (rec.origin_s != frame["obs_time_s"].iloc[i+2]
                or rec.target_s != rec.origin_s + 300):
            raise ValueError("Misaligned forecast")
        previous = float(frame["Tchws_set_CHI_applied"].iloc[i+2])
        residual = rec.max_normalized_residual if rec.evidence_availability == "VALID" else None
        yield Inputs({a: tuple(forecasts[a][i]) for a in ACTIONS},
                     (rec.low_supported, rec.high_supported),
                     previous if previous in ACTIONS else None, residual,
                     bool(complete[i] and rec.retained and not rec.support_unknown))


def replay(eid, frame, origins, rules, cost, pooled):
    schedule = RecordedSchedule(tuple(frame["Tchws_set_CHI_recorded"].astype(float)))
    if len(origins) != 285 or len(schedule.values_k) != 288:
        raise ValueError("Incomplete replay")
    for policy in POLICIES:
        controller = Baseline(policy, rules, cost, pooled)
        for i, inputs in enumerate(origins, start=3):
            screen, outcome = controller.step(inputs)
            yield dict(policy=policy, episode=eid, step=i, origin_s=float(frame.action_time_s.iloc[i]),
                       target_s=float(frame.obs_time_s.iloc[i]), recorded_k=schedule.at(i),
                       previous_k=inputs.previous_k, supported=inputs.supported,
                       predictions=[inputs.predictions[a] for a in ACTIONS],
                       residual_z=inputs.residual_z, valid=inputs.valid,
                       proposed=asdict(screen), **asdict(outcome), override_k=None)


def summarize(rows):
    if len(rows) != 4560 or any(r["control_authorized"] or r["override_k"] is not None
                                for r in rows):
        raise ValueError("Invalid replay")
    selected = [r["shadow_candidate_k"] for r in rows if not r["backup"]]
    return dict(origins=len(rows), modes=dict(Counter(r["mode"] for r in rows)),
                screens=dict(Counter(r["proposed"]["reason"] for r in rows)),
                alerts=sum(r["alert"] for r in rows), backup=sum(r["backup"] for r in rows),
                low=selected.count(ACTIONS[0]), high=selected.count(ACTIONS[1]))


def run(root, out, *, synthetic=False):
    if synthetic is not True:
        raise ValueError("C14 is synthetic only")
    if out.exists():
        raise FileExistsError(out)
    expected = verify_predecessor(root)
    contract, specs, _ = checked()
    rules, cost = load_rules(), load_cost()
    refs = root / "frozen_refs"
    models, _ = load_frozen_c08_bank(refs / "c08_bank")
    rules_path = refs / "c09_rules_manifest.json"
    monitor = TrainDerivedRules(**json.loads(rules_path.read_text())["rules"])
    if (rules.limits != tuple(LIMITS[t] for t in TARGETS)
            or monitor.alarm_threshold_z[FULL] != rules.alarm
            or monitor.exclusion_threshold_z[FULL] != rules.critical):
        raise ValueError("Threshold drift")
    config, _ = load_c09_config(Path("configs/c09.yaml"), contract=contract)
    frames, _ = synthetic_inputs(specs, yaml.safe_load(Path("configs/c08.yaml").read_text()),
                                 synthetic=True)
    train = {k: v for k, v in frames.items() if specs[k]["split"] == "train"}
    tune = sorted(k for k in frames if specs[k]["split"] == "tune")
    windows = Counter(specs[k]["source_window_id"] for k in tune)
    if (len(windows) != 8 or set(windows.values()) != {2}
            or set(windows) != set(contract["source_window_ids"]["tune"])
            or set(windows) & {specs[k]["source_window_id"] for k in train}):
        raise ValueError("Invalid development membership")
    bank, sparse, _ = build_synthetic_conformal_banks(
        train_frames=train, specs=specs, c08_bank=models, c05_contract=contract, seed=42)
    freeze = build_model_freeze_manifest(bank_dir=refs / "c08_bank", rules_manifest_path=rules_path,
                                         synth_bank=bank, blocked_bank=sparse,
                                         c05_contract=contract, seed=42)
    if freeze["freeze_manifest_sha256"] != expected:
        raise ValueError("Local synthetic bank drift")
    support = build_frozen_support_models(train, specs, models)
    rows = []
    for eid in tune:
        frame = frames[eid]
        origins = list(episode_inputs(frame, specs[eid], models, support, monitor, config))
        rows.extend(replay(eid, frame, origins, rules, cost, bank))
    result = dict(checkpoint="C14", evidence_tier=TIER, control_authorized=False,
                  gate_a="BLOCKED", freeze=expected, config=digest(Path("configs/c14.yaml")),
                  episodes=len(tune), windows=len(windows), history_rows_per_episode=3,
                  pooled_count=bank.pooled_count, pooled_quantile=bank.pooled,
                  half_widths_k=[float(bank.pooled * s) for s in bank.scales],
                  policies={p: summarize([r for r in rows if r["policy"] == p]) for p in POLICIES})
    out.mkdir(parents=True)
    with (out / "trace.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    result["trace_sha256"] = digest(out / "trace.jsonl")
    (out / "summary.json").write_text(json.dumps(result, sort_keys=True, indent=2,
                                                 allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--c12", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.c12, args.out, synthetic=args.synthetic), sort_keys=True))
