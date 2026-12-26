"""Unit, equivalence, persistence, and verification checks for C15 (B5-B7 + Proposed)."""

from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import pytest
import yaml

from experiments.c05_split import checked
from experiments.c11_optimize import BASE, case as c11_case, fixture_bank, manager as c11_manager
from experiments.c15_validate import run as run_c15
from experiments.c15_verify import verify as verify_c15
from models.calibration import Group
from models.features import TARGETS
from models.hypotheses import HYPOTHESES, HypothesisEvidence, HypothesisManager
from recovery.gate import ACTIONS, HIGH, LOW, Cost, load_cost
from recovery.strong import POLICIES, StrongInputs, StrongPolicy, load_rules, select_b5_hypothesis

RULES = load_rules()
COST = load_cost()
BANK = fixture_bank()
H0 = HYPOTHESES[0]
H3 = HYPOTHESES[3]


def _make_inputs(
    retained=(H0, H3),
    *,
    sup_by_h=None,
    av_by_h=None,
    z_by_h=None,
    alarm_by_h=None,
    preds_low=None,
    preds_high=None,
    quality=None,
    prev=LOW,
    valid=True,
) -> StrongInputs:
    sup_by_h = sup_by_h or {}
    av_by_h = av_by_h or {}
    z_by_h = z_by_h or {}
    alarm_by_h = alarm_by_h or {}
    ret_set = set(retained)
    mgr = HypothesisManager()
    ev = {}
    sup = {}
    for h in HYPOTHESES:
        in_r = h in ret_set
        ev[h] = HypothesisEvidence(
            hypothesis=h,
            omitted_sensor=None if h == H0 else h.replace("H_omit_", ""),
            evidence_availability=av_by_h.get(h, "VALID"),
            compatible=in_r,
            excluded_by_rule=not in_r,
            alarm_active=alarm_by_h.get(h, False),
            inconsistency_streak=0 if in_r else 3,
            max_normalized_residual=z_by_h.get(h, 0.5),
        )
        lo_ok, hi_ok = sup_by_h.get(h, (True, True))
        sup[h] = {"low_supported": lo_ok, "high_supported": hi_ok}
    dec = mgr.evaluate_origin(
        episode_id="ep_test",
        source_window_id="w_test",
        origin_s=600.0,
        target_s=900.0,
        logged_action_k=LOW,
        evidence_by_h=ev,
        candidate_support_by_h=sup,
    )
    pl = dict(preds_low) if preds_low is not None else {h: BASE for h in retained}
    ph = dict(preds_high) if preds_high is not None else {h: BASE for h in retained}
    q = quality if quality is not None else {h: "clean" for h in retained}
    return StrongInputs(
        decision=dec,
        predictions={LOW: pl, HIGH: ph},
        quality=q,
        previous_k=prev,
        valid=valid,
    )


def test_config_and_non_synthetic_guard(tmp_path):
    assert set(POLICIES) == {"B5", "B6", "B7", "Proposed"}
    bad_cfg = tmp_path / "c15.yaml"
    raw = yaml.safe_load(Path("configs/c15.yaml").read_text(encoding="utf-8"))
    raw["tuning_trials"] = 1
    bad_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid C15 contract"):
        load_rules(bad_cfg)
    with pytest.raises(ValueError, match="SYNTHETIC_ONLY"):
        run_c15(tmp_path, tmp_path / "out", synthetic=False)


def test_b5_causal_selection_and_aggressive_hazard():
    # Residual tie prefers H0_full; smaller residual selects retained omit-one hypothesis
    x_tie = _make_inputs(retained=HYPOTHESES, z_by_h={h: 0.4 for h in HYPOTHESES})
    assert select_b5_hypothesis(x_tie.decision) == H0

    x_min = _make_inputs(
        retained=HYPOTHESES,
        z_by_h={**{h: 1.5 for h in HYPOTHESES}, H3: 0.25},
        av_by_h={HYPOTHESES[1]: "DIAGNOSTIC_ONLY"},
    )
    assert select_b5_hypothesis(x_min.decision) == H3

    # H_omit_Tchw_supply flagged DIAGNOSTIC_ONLY is skipped in favor of VALID H3 even if z smaller
    x_av = _make_inputs(
        retained=(H0, HYPOTHESES[1], H3),
        av_by_h={H0: "DIAGNOSTIC_ONLY", HYPOTHESES[1]: "DIAGNOSTIC_ONLY", H3: "VALID"},
        z_by_h={H0: 0.01, HYPOTHESES[1]: 0.01, H3: 2.0},
    )
    assert select_b5_hypothesis(x_av.decision) == H3

    # Hazard: B5 trusts H3 when H3 fits inside limits, while B6/Proposed abstain because H0 breaches LIMITS
    x_haz = _make_inputs(
        retained=(H0, H3),
        z_by_h={H0: 3.1, H3: 0.2},
        preds_low={H0: (303.0, 295.0, 286.0), H3: BASE},
        preds_high={H0: (303.0, 295.0, 286.0), H3: BASE},
    )
    s5, o5 = StrongPolicy("B5", RULES, COST, BANK).step(x_haz)
    s6, o6 = StrongPolicy("B6", RULES, COST, BANK).step(x_haz)
    sp, op = StrongPolicy("Proposed", RULES, COST, BANK).step(x_haz)
    assert s5.selected_hypothesis == H3 and o5.shadow_candidate_k == HIGH and not o5.backup
    assert s6.candidate_k is None and o6.backup and op.backup
    assert (o6.mode, o6.alert, o6.backup, o6.shadow_candidate_k, o6.delay_remaining, o6.streak) == (
        op.mode, op.alert, op.backup, op.shadow_candidate_k, op.delay_remaining, op.streak
    )


def test_b6_equals_proposed_exhaustively_and_order_invariant():
    # Enumerate subsets, prediction boxes, and support pairs comparing B6 vs Proposed step-by-step
    for idx_mask, lo_t, hi_t, sup0, sup1 in product(
        ([0, 3], [0, 2, 5], [3], list(range(8))),
        (298.0, 300.0, 301.5, 303.0),
        (298.0, 300.0, 302.0),
        ((True, True), (False, True), (True, False), (False, False)),
        ((True, True), (False, True)),
    ):
        retained = tuple(HYPOTHESES[i] for i in idx_mask)
        pl = {h: (lo_t, 295.0, 286.0) for h in retained}
        ph = {h: (hi_t, 295.0, 286.0) for h in retained}
        sup_map = {retained[0]: sup0}
        if len(retained) > 1:
            sup_map[retained[1]] = sup1
        x = _make_inputs(retained=retained, sup_by_h=sup_map, preds_low=pl, preds_high=ph)
        s6, o6 = StrongPolicy("B6", RULES, COST, BANK).step(x)
        sp, op = StrongPolicy("Proposed", RULES, COST, BANK).step(x)
        assert (s6.candidate_k, s6.feasible) == (sp.candidate_k, sp.feasible)
        assert (o6.mode, o6.alert, o6.backup, o6.shadow_candidate_k, o6.delay_remaining, o6.streak) == (
            op.mode, op.alert, op.backup, op.shadow_candidate_k, op.delay_remaining, op.streak
        )
        assert not o6.control_authorized and not op.control_authorized

    # Hypothesis key permutation invariance
    x_ord = _make_inputs(retained=HYPOTHESES)
    dec_rev = replace(
        x_ord.decision,
        retained_hypotheses=tuple(reversed(x_ord.decision.retained_hypotheses)),
        per_hypothesis=dict(reversed(list(x_ord.decision.per_hypothesis.items()))),
    )
    x_rev = replace(x_ord, decision=dec_rev)
    for pol in POLICIES:
        assert StrongPolicy(pol, RULES, COST, BANK).step(x_ord) == StrongPolicy(pol, RULES, COST, BANK).step(x_rev)


def test_b7_pooled_never_uses_grouped_and_blocks_when_sparse():
    # In fixture_bank(), clean grouped width = 1.0 (300 +/- 1 fits [298,302]), while pooled width = 1.0 if q=1.
    # Make a bank where grouped allows (0.5) while pooled exceeds limits (q=3.0 -> +/-3.0 breaches [298,302])
    wide_pool = replace(BANK, pooled=3.0)
    x = _make_inputs(retained=(H0, H3))
    s6, o6 = StrongPolicy("B6", RULES, COST, wide_pool).step(x)
    s7, o7 = StrongPolicy("B7", RULES, COST, wide_pool).step(x)
    assert s6.candidate_k == HIGH and not o6.backup
    assert s7.reason == "LIMIT" and s7.candidate_k is None and o7.backup

    for bad_bank in (
        None,
        fixture_bank(True),
        replace(BANK, pooled_count=39),
        replace(BANK, pooled=-1.0),
        replace(BANK, scales=(0.0, 1.0, 1.0)),
    ):
        s, o = StrongPolicy("B7", RULES, COST, bad_bank).step(x)
        assert s.reason == "CALIBRATION_BLOCKED" and o.backup and o.alert


@pytest.mark.parametrize("policy", tuple(POLICIES))
def test_persistence_timeout_and_fail_closed_invariants(policy):
    actor = StrongPolicy(policy, RULES, COST, BANK)
    good = _make_inputs(retained=(H0, H3))
    s_to, o_to = actor.step(good, timed_out=True)
    assert s_to.reason == "TIMEOUT" and o_to.alert and o_to.backup
    seq = [actor.step(good)[1] for _ in range(6)]
    assert [r.mode for r in seq] == ["ESCALATED"] * 3 + ["CONSERVATIVE"] * 2 + ["NORMAL"]
    assert all(r.control_authorized is False for r in seq)

    # Bad inputs fail closed without oracle leak
    with pytest.raises(TypeError):
        actor.step(good, evaluator_truth=True)
    bad_alias = replace(good, predictions={LOW: {H0: BASE, H3: BASE}})
    bad_alias = replace(bad_alias, predictions={LOW: bad_alias.predictions[LOW], HIGH: bad_alias.predictions[LOW]})
    for bad in (
        None,
        replace(good, valid=False),
        replace(good, previous_k=299.0),
        bad_alias,
        replace(good, quality={H0: "unknown", H3: "clean"}),
        replace(good, predictions={LOW: {H0: (300.0, float("nan"), 286.0), H3: BASE}, HIGH: {H0: BASE, H3: BASE}}),
    ):
        sc, out = StrongPolicy(policy, RULES, COST, BANK).step(bad)
        assert out.alert and out.backup and sc.candidate_k is None and out.shadow_candidate_k is None
    assert StrongPolicy(policy, RULES, COST, BANK).step(good, timed_out=1)[1].backup


def test_c15_verify_reconstructs_and_rejects_tampering(tmp_path):
    # Construct a minimal compliant C15 run layout reusing real C05 tune IDs + C12 freeze schema (100% deterministic, <1s)
    _, specs, _ = checked()
    tune_ids = sorted(k for k, v in specs.items() if v["split"] == "tune")
    c12_dir = tmp_path / "c12"
    c12_dir.mkdir()
    scales_map = {t: 1.0 for t in TARGETS}
    grouped_q = {f"{h}|{q}|supported": 1.0 for h in HYPOTHESES for q in ("clean", "degraded")}
    freeze = {
        "freeze_manifest_sha256": "abc123",
        "c10_calibration_contract": {
            "synthetic_contract_bank": {
                "scales_k": scales_map,
                "grouped_quantiles": grouped_q,
                "pooled_quantile": 1.0,
            }
        },
    }
    (c12_dir / "model_freeze_manifest.json").write_text(json.dumps(freeze), encoding="utf-8")

    # Test verification tamper checks directly when real run artifacts exist or using fast synthetic fixture trace
    x_ok = _make_inputs(retained=(H0, H3))
    c15_run = tmp_path / "c15"
    c15_run.mkdir()
    from recovery.baselines import Baseline, Inputs as BaseInputs, POLICIES as C14_P, load_rules as load_c14
    from recovery.fallback import RecordedSchedule

    r14 = load_c14()
    tune_rows = []
    for eid in tune_ids:
        start_s = float(specs[eid]["start_time_s"])
        sched = RecordedSchedule((LOW,) * 288)
        for p in C14_P:
            ctrl = Baseline(p, r14, COST, BANK)
            bx = BaseInputs({LOW: BASE, HIGH: BASE}, (True, True), LOW, 0.5, True)
            for i in range(3, 288):
                sc, out = ctrl.step(bx)
                tune_rows.append(
                    {
                        "slice": "clean_tune",
                        "policy": p,
                        "episode": eid,
                        "step": i,
                        "origin_s": start_s + i * 300.0,
                        "target_s": start_s + (i + 1) * 300.0,
                        "recorded_k": sched.at(i),
                        "previous_k": bx.previous_k,
                        "supported": list(bx.supported),
                        "predictions": [list(bx.predictions[a]) for a in ACTIONS],
                        "residual_z": bx.residual_z,
                        "valid": True,
                        "proposed": asdict(sc),
                        **asdict(out),
                        "override_k": None,
                    }
                )
        for p in POLICIES:
            ctrl = StrongPolicy(p, RULES, COST, BANK)
            for i in range(3, 288):
                sc, out = ctrl.step(x_ok)
                tune_rows.append(
                    {
                        "slice": "clean_tune",
                        "policy": p,
                        "episode": eid,
                        "step": i,
                        "origin_s": start_s + i * 300.0,
                        "target_s": start_s + (i + 1) * 300.0,
                        "recorded_k": sched.at(i),
                        "previous_k": x_ok.previous_k,
                        "retained_hypotheses": list(x_ok.decision.retained_hypotheses),
                        "quality": dict(x_ok.quality),
                        "supported_by_h": {
                            h: [x_ok.decision.per_hypothesis[h].low_supported, x_ok.decision.per_hypothesis[h].high_supported]
                            for h in HYPOTHESES
                        },
                        "availability_by_h": {h: x_ok.decision.per_hypothesis[h].evidence_availability for h in HYPOTHESES},
                        "residual_z_by_h": {h: x_ok.decision.per_hypothesis[h].max_normalized_residual for h in HYPOTHESES},
                        "alarm_by_h": {h: x_ok.decision.per_hypothesis[h].alarm_active for h in HYPOTHESES},
                        "predictions": {str(a): {h: list(x_ok.predictions[a][h]) for h in x_ok.decision.retained_hypotheses} for a in ACTIONS},
                        "abstention_signal": False,
                        "valid": True,
                        "proposed": asdict(sc),
                        **asdict(out),
                        "override_k": None,
                    }
                )

    from models.quality_fixtures import load_and_validate_quality_manifest

    q_fx = load_and_validate_quality_manifest(Path("data/quality_manifest.yaml"))["fixtures"]
    fx_rows = []
    for fx in q_fx:
        eid = fx.source_episode_id
        start_s = float(specs[eid]["start_time_s"])
        for row in tune_rows[: 8 * 285]:
            if row["episode"] == tune_ids[0]:
                copy_r = json.loads(json.dumps(row))
                copy_r["slice"] = "c06_fixtures"
                copy_r["episode"] = fx.fixture_id
                copy_r["origin_s"] = start_s + copy_r["step"] * 300.0
                copy_r["target_s"] = copy_r["origin_s"] + 300.0
                fx_rows.append(copy_r)

    (c15_run / "trace_tune.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in tune_rows) + "\n", encoding="utf-8")
    (c15_run / "trace_fixtures.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in fx_rows) + "\n", encoding="utf-8")
    (c15_run / "policy_comparison.csv").write_text("slice,policy\n", encoding="utf-8")

    def _pol_sum(sub_rows):
        out_m = {}
        for p in (*C14_P, *POLICIES):
            sub = [r for r in sub_rows if r["policy"] == p]
            sel = [r["shadow_candidate_k"] for r in sub if not r["backup"]]
            from collections import Counter
            out_m[p] = dict(
                origins=len(sub),
                modes=dict(Counter(r["mode"] for r in sub)),
                screens=dict(Counter(r["proposed"]["reason"] for r in sub)),
                alerts=sum(1 for r in sub if r["alert"]),
                backup=sum(1 for r in sub if r["backup"]),
                low=sel.count(LOW),
                high=sel.count(HIGH),
            )
        return out_m

    summary = {
        "checkpoint": "C15",
        "evidence_tier": "SYNTHETIC_ONLY",
        "control_authorized": False,
        "gate_a": "BLOCKED",
        "freeze": "abc123",
        "config": sha256(Path("configs/c15.yaml").read_bytes()).hexdigest(),
        "half_widths_k": [1.0, 1.0, 1.0],
        "clean_tune": {
            "policies": _pol_sum(tune_rows),
            "b6_vs_proposed_equivalence": {"outcome_mismatches": 0},
        },
        "c06_fixtures": {
            "policies": _pol_sum(fx_rows),
            "b6_vs_proposed_equivalence": {"outcome_mismatches": 0},
        },
        "trace_tune_sha256": sha256((c15_run / "trace_tune.jsonl").read_bytes()).hexdigest(),
        "trace_fixtures_sha256": sha256((c15_run / "trace_fixtures.jsonl").read_bytes()).hexdigest(),
        "policy_comparison_sha256": sha256((c15_run / "policy_comparison.csv").read_bytes()).hexdigest(),
    }
    (c15_run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    res = verify_c15(c15_run, c12_dir)
    assert res["total_decisions_verified"] == 59280
    assert res["b6_vs_proposed_mismatches"] == 0

    # Tampering summary triggers immediate rejection
    bad_summary = dict(summary, control_authorized=True)
    (c15_run / "summary.json").write_text(json.dumps(bad_summary), encoding="utf-8")
    with pytest.raises(ValueError, match="Governance violation"):
        verify_c15(c15_run, c12_dir)
