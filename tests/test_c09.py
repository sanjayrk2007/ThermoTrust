"""Checkpoint C09 tests — causal consistency monitor, hypothesis manager & verification."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from experiments.c05_split import checked
from experiments.c08_train import inputs as load_c08_inputs, run as train_c08_bank
from experiments.c09_monitor import run_c09
from experiments.c09_verify import compare_runs, verify_single_run
from models.features import COMMAND, SENSOR_CHANNELS, SUBSETS, TARGETS, build_episode
from models.hypotheses import (
    HYPOTHESES,
    HypothesisEvidence,
    HypothesisManager,
)
from models.monitor import (
    ActionSupportModel,
    CausalConsistencyMonitor,
    MonitorConfigError,
    MonitorRuntimeError,
    TrainDerivedRules,
    derive_training_rules,
    evaluate_physics_checks,
    load_c09_config,
    run_causal_episode_monitor,
)
from models.subsets import load_bank


@pytest.fixture(scope="module")
def c09_env(tmp_path_factory):
    contract, specs, _ = checked()
    cfg, cfg_sha = load_c09_config(contract=contract)
    c08_cfg = yaml.safe_load(Path("configs/c08.yaml").read_text(encoding="utf-8"))
    frames, _ = load_c08_inputs(specs, c08_cfg, True)

    bank_dir = tmp_path_factory.mktemp("c09_bank") / "synthetic_bank"
    train_c08_bank(bank_dir, synthetic=True)
    bank = load_bank(bank_dir)

    train_ids = sorted(k for k, s in specs.items() if s["split"] == "train")
    tune_ids = sorted(k for k, s in specs.items() if s["split"] == "tune")
    train_frames = {eid: frames[eid] for eid in train_ids}
    support_models = {
        h: ActionSupportModel.from_training_episodes(
            [build_episode(frames[eid], eid, specs[eid], h) for eid in train_ids],
            bank[h].preprocessor,
            h,
            cfg["actions_k"],
        )
        for h in HYPOTHESES
    }
    rules = derive_training_rules(train_frames, specs, cfg, cfg_sha)
    return {
        "contract": contract,
        "specs": specs,
        "cfg": cfg,
        "cfg_sha": cfg_sha,
        "frames": frames,
        "bank_dir": bank_dir,
        "bank": bank,
        "support_models": support_models,
        "rules": rules,
        "train_ids": train_ids,
        "tune_ids": tune_ids,
    }


def test_vectorized_equals_streaming_and_future_invariance(c09_env) -> None:
    specs = c09_env["specs"]
    eid = c09_env["tune_ids"][0]
    df = c09_env["frames"][eid].copy(deep=True)
    kwargs = dict(
        bank=c09_env["bank"],
        support_models=c09_env["support_models"],
        rules=c09_env["rules"],
        cfg=c09_env["cfg"],
    )

    batch_res = run_causal_episode_monitor(df, specs[eid], **kwargs)

    # Row-by-row streaming execution
    mon = CausalConsistencyMonitor(**kwargs)
    mon.reset(episode_id=eid, source_window_id=specs[eid]["source_window_id"])
    rows = df.to_dict(orient="records")
    stream_decs = []
    for k, r in enumerate(rows):
        nxt = float(rows[k + 1][COMMAND]) if k + 1 < len(rows) else None
        out = mon.observe_step(r, episode_id=eid, source_window_id=specs[eid]["source_window_id"], next_logged_action_k=nxt)
        if k < len(rows) - 1 and out["decision"] is not None:
            stream_decs.append(out["decision"])

    assert len(batch_res["origin_decisions"]) == len(stream_decs) == 285
    for d_b, d_s in zip(batch_res["origin_decisions"], stream_decs):
        db = d_b.to_dict()
        ds = d_s.to_dict()
        for k in db:
            if k != "per_hypothesis":
                assert db[k] == ds[k]
        for h in HYPOTHESES:
            hb, hs = db["per_hypothesis"][h], ds["per_hypothesis"][h]
            for hk in hb:
                if hk in ("residuals_k", "normalized_residuals"):
                    for t in TARGETS:
                        if hb[hk][t] is None:
                            assert hs[hk][t] is None
                        else:
                            assert hb[hk][t] == pytest.approx(hs[hk][t], abs=1e-11)
                elif hk == "max_normalized_residual":
                    if hb[hk] is None:
                        assert hs[hk] is None
                    else:
                        assert hb[hk] == pytest.approx(hs[hk], abs=1e-11)
                else:
                    assert hb[hk] == hs[hk]

    # Future-data invariance: mutate sensors from step 50 onward and verify origins 0..46 (steps 2..48) are identical.
    fut_df = df.copy(deep=True)
    fut_df.loc[50:, list(SENSOR_CHANNELS)] = fut_df.loc[50:, list(SENSOR_CHANNELS)] + 25.0
    fut_res = run_causal_episode_monitor(fut_df, specs[eid], **kwargs)
    for idx in range(47):  # origins step_idx 2..48 -> completely untouched by step >= 50
        assert batch_res["origin_decisions"][idx].to_dict() == fut_res["origin_decisions"][idx].to_dict()


@pytest.mark.parametrize("suspect", list(SENSOR_CHANNELS))
def test_suspect_channel_invariance(suspect: str, c09_env) -> None:
    specs = c09_env["specs"]
    eid = c09_env["tune_ids"][0]
    df = c09_env["frames"][eid].copy(deep=True)
    kwargs = dict(
        bank=c09_env["bank"],
        support_models=c09_env["support_models"],
        rules=c09_env["rules"],
        cfg=c09_env["cfg"],
    )
    clean_res = run_causal_episode_monitor(df, specs[eid], **kwargs)

    dirty = df.copy(deep=True)
    dirty.loc[10:80, suspect] = dirty.loc[10:80, suspect] + 250.0
    dirty.loc[81:100, suspect] = np.nan
    dirty[f"{suspect}_valid"] = 1
    dirty.loc[81:120, f"{suspect}_valid"] = 0
    dirty_res = run_causal_episode_monitor(dirty, specs[eid], **kwargs)

    h_omit = f"H_omit_{suspect}"
    for dc, dd in zip(clean_res["origin_decisions"], dirty_res["origin_decisions"]):
        rc = dc.per_hypothesis[h_omit]
        rd = dd.per_hypothesis[h_omit]
        assert rc.to_dict() == rd.to_dict()


def test_leakage_guards_gaps_resets_and_mismatches(c09_env) -> None:
    specs = c09_env["specs"]
    eid = c09_env["tune_ids"][0]
    wid = specs[eid]["source_window_id"]
    df = c09_env["frames"][eid].copy(deep=True)
    kwargs = dict(
        bank=c09_env["bank"],
        support_models=c09_env["support_models"],
        rules=c09_env["rules"],
        cfg=c09_env["cfg"],
    )

    # Reject forbidden evaluator/fixture keys
    leaked_df = df.copy()
    leaked_df["fixture_id"] = "bad_fx"
    with pytest.raises(MonitorRuntimeError):
        run_causal_episode_monitor(leaked_df, specs[eid], **kwargs)

    # Missingness & invalid flags never disprove H0 and support fails closed
    miss_df = df.copy()
    miss_df["Tcw_returnPipe_valid"] = 1
    miss_df.loc[10:25, "Tcw_returnPipe"] = np.nan
    miss_df.loc[10:25, "Tcw_returnPipe_valid"] = 0
    miss_res = run_causal_episode_monitor(miss_df, specs[eid], **kwargs)
    for d in miss_res["origin_decisions"]:
        assert d.per_hypothesis["H0_full"].retained is True
    # At step 12 (origin idx 10), H0_full is UNCERTAIN and support fails closed
    d12 = miss_res["origin_decisions"][10]
    assert d12.per_hypothesis["H0_full"].plausibility_status == "UNCERTAIN"
    assert d12.per_hypothesis["H0_full"].low_supported is False
    assert d12.per_hypothesis["H0_full"].high_supported is False

    # Cross-episode switch without reset() raises; reset() clears exclusions
    mon = CausalConsistencyMonitor(**kwargs)
    mon.reset(episode_id=eid, source_window_id=wid)
    mon._excluded["H0_full"] = True
    rows = df.to_dict(orient="records")
    with pytest.raises(MonitorRuntimeError):
        mon.observe_step(rows[0], episode_id="other_ep", source_window_id="other_win")
    mon.reset(episode_id="other_ep", source_window_id="other_win")
    assert mon._excluded["H0_full"] is False
    assert mon._inconsistency_streak["H0_full"] == 0

    # Gap jump & command mismatch handling via streaming observe_step
    mon2 = CausalConsistencyMonitor(**kwargs)
    mon2.reset(episode_id=eid, source_window_id=wid)
    for k in range(5):
        out = mon2.observe_step(rows[k], episode_id=eid, source_window_id=wid)
        if k == 0:
            assert out["evidence_by_h"]["H0_full"].evidence_availability == "PENDING_STARTUP"
        elif k >= 3:
            assert out["decision"] is not None

    gap_row = dict(rows[5])
    gap_row["obs_time_s"] = float(gap_row["obs_time_s"]) + 600.0
    gap_row["action_time_s"] = float(gap_row["obs_time_s"]) - 300.0
    gap_out = mon2.observe_step(gap_row, episode_id=eid, source_window_id=wid)
    assert gap_out["evidence_by_h"]["H0_full"].evidence_availability == "UNAVAILABLE_GAP"

    bad_act = dict(rows[6])
    bad_act["obs_time_s"] = float(gap_row["obs_time_s"]) + 300.0
    bad_act["action_time_s"] = float(gap_row["obs_time_s"])
    bad_act[COMMAND] = float(bad_act["Tchws_set_CHI_applied"]) + 1.0  # mismatch!
    bad_out = mon2.observe_step(bad_act, episode_id=eid, source_window_id=wid)
    assert bad_out["evidence_by_h"]["H0_full"].evidence_availability == "UNAVAILABLE_MISMATCH"


def test_hypothesis_manager_states_fail_closed_and_empty_set() -> None:
    mgr = HypothesisManager(HYPOTHESES, unknown_support_fails_closed=True)

    def _ev(h: str, *, avail="VALID", excluded=False):
        return HypothesisEvidence(
            hypothesis=h,
            omitted_sensor=SUBSETS[h],
            evidence_availability=avail,
            compatible=not excluded,
            excluded_by_rule=excluded,
            alarm_active=excluded,
            inconsistency_streak=3 if excluded else 0,
        )

    # Case 1: All 4 plausibility states & BOTH_CANDIDATES_SUPPORTED vs fail-closed unknown support
    ev_map = {
        "H0_full": _ev("H0_full", avail="VALID", excluded=True),       # INCOMPATIBLE
        "H_omit_Mchw": _ev("H_omit_Mchw", avail="PENDING_STARTUP"),    # UNCERTAIN
        **{
            h: _ev(h, avail="VALID")
            for h in HYPOTHESES
            if h not in ("H0_full", "H_omit_Mchw")
        },
    }
    sup_map = {h: {"low_supported": True, "high_supported": h != "H_omit_Twb_outside"} for h in HYPOTHESES}
    sup_map["H_omit_Mchw"] = {"low_supported": None, "high_supported": True}  # unknown fails closed!
    dec = mgr.evaluate_origin(
        episode_id="ep1",
        source_window_id="w1",
        origin_s=600.0,
        target_s=900.0,
        logged_action_k=285.95,
        evidence_by_h=ev_map,
        candidate_support_by_h=sup_map,
    )
    assert dec.per_hypothesis["H0_full"].plausibility_status == "INCOMPATIBLE"
    assert dec.per_hypothesis["H_omit_Mchw"].plausibility_status == "UNCERTAIN"
    assert dec.per_hypothesis["H_omit_Mchw"].low_supported is False
    assert dec.per_hypothesis["H_omit_Mchw"].support_unknown is True
    assert dec.per_hypothesis["H_omit_Twb_outside"].plausibility_status == "PLAUSIBLE_SUPPORTED"
    assert dec.common_low_supported is False
    assert dec.common_high_supported is False
    assert dec.manager_outcome == "NO_COMMON_SUPPORTED_ACTION"
    assert dec.abstention_signal is True
    assert dec.control_authorized is False
    assert dec.calibrated_bounds_claimed is False

    # Case 2: PLAUSIBLE_UNSUPPORTED
    sup_zero = {h: {"low_supported": False, "high_supported": False} for h in HYPOTHESES}
    ev_all_valid = {h: _ev(h, avail="VALID") for h in HYPOTHESES}
    dec_unsup = mgr.evaluate_origin(
        episode_id="ep1",
        source_window_id="w1",
        origin_s=600.0,
        target_s=900.0,
        logged_action_k=285.95,
        evidence_by_h=ev_all_valid,
        candidate_support_by_h=sup_zero,
    )
    assert dec_unsup.per_hypothesis["H0_full"].plausibility_status == "PLAUSIBLE_UNSUPPORTED"
    assert dec_unsup.ambiguity is True
    assert dec_unsup.retained_count == 8

    # Case 3: Single candidate LOW vs HIGH vs BOTH
    sup_low_only = {h: {"low_supported": True, "high_supported": False} for h in HYPOTHESES}
    assert (
        mgr.evaluate_origin(
            episode_id="ep1", source_window_id="w1", origin_s=600.0, target_s=900.0,
            logged_action_k=285.95, evidence_by_h=ev_all_valid, candidate_support_by_h=sup_low_only,
        ).manager_outcome
        == "SINGLE_CANDIDATE_LOW_SUPPORTED"
    )
    sup_high_only = {h: {"low_supported": False, "high_supported": True} for h in HYPOTHESES}
    assert (
        mgr.evaluate_origin(
            episode_id="ep1", source_window_id="w1", origin_s=600.0, target_s=900.0,
            logged_action_k=286.15, evidence_by_h=ev_all_valid, candidate_support_by_h=sup_high_only,
        ).manager_outcome
        == "SINGLE_CANDIDATE_HIGH_SUPPORTED"
    )
    sup_both = {h: {"low_supported": True, "high_supported": True} for h in HYPOTHESES}
    assert (
        mgr.evaluate_origin(
            episode_id="ep1", source_window_id="w1", origin_s=600.0, target_s=900.0,
            logged_action_k=285.95, evidence_by_h=ev_all_valid, candidate_support_by_h=sup_both,
        ).manager_outcome
        == "BOTH_CANDIDATES_SUPPORTED"
    )

    # Case 4: Empty retained set MUST NEVER vacuously authorize candidates!
    ev_all_excl = {h: _ev(h, avail="VALID", excluded=True) for h in HYPOTHESES}
    dec_empty = mgr.evaluate_origin(
        episode_id="ep1",
        source_window_id="w1",
        origin_s=600.0,
        target_s=900.0,
        logged_action_k=285.95,
        evidence_by_h=ev_all_excl,
        candidate_support_by_h=sup_both,
    )
    assert dec_empty.retained_count == 0
    assert dec_empty.common_low_supported is False
    assert dec_empty.common_high_supported is False
    assert dec_empty.manager_outcome == "NO_RETAINED_HYPOTHESIS"
    assert dec_empty.abstention_signal is True


def test_persistence_vs_diagnostic_only_and_physics_prerequisites(c09_env) -> None:
    specs = c09_env["specs"]
    eid = c09_env["train_ids"][0]
    df = c09_env["frames"][eid].copy(deep=True)
    # Use a rule with require_logged_support_for_exclusion=True and check persistent vs 1-step spike
    rules_strict = TrainDerivedRules(
        checkpoint="C09",
        config_sha256=c09_env["cfg_sha"],
        oof_folds=5,
        train_windows=c09_env["rules"].train_windows,
        scales_k=c09_env["rules"].scales_k,
        alarm_threshold_z={h: 3.0 for h in HYPOTHESES},
        exclusion_threshold_z={h: 5.0 for h in HYPOTHESES},
        persistence_steps=3,
        require_logged_support_for_exclusion=False,  # isolate pure persistence mechanics
        require_non_imputed_history_for_exclusion=True,
        allow_h0_missingness_exclusion=False,
    ).with_hash()

    kwargs = dict(
        bank=c09_env["bank"],
        support_models=c09_env["support_models"],
        rules=rules_strict,
        cfg=c09_env["cfg"],
    )

    # Single 1-step spike at step 20 with persistence=5 (exceeding 3-lag ARX echo window) raises alarm without excluding H0_full.
    rules_persist5 = TrainDerivedRules(
        checkpoint="C09",
        config_sha256=c09_env["cfg_sha"],
        oof_folds=5,
        train_windows=c09_env["rules"].train_windows,
        scales_k=c09_env["rules"].scales_k,
        alarm_threshold_z={h: 3.0 for h in HYPOTHESES},
        exclusion_threshold_z={h: 5.0 for h in HYPOTHESES},
        persistence_steps=5,
        require_logged_support_for_exclusion=False,
        require_non_imputed_history_for_exclusion=True,
        allow_h0_missingness_exclusion=False,
    ).with_hash()
    kwargs_p5 = dict(
        bank=c09_env["bank"],
        support_models=c09_env["support_models"],
        rules=rules_persist5,
        cfg=c09_env["cfg"],
    )

    spike_df = df.copy(deep=True)
    spike_df.loc[20, "Tcw_returnPipe"] += 15.0
    res_spike = run_causal_episode_monitor(spike_df, specs[eid], **kwargs_p5)
    assert res_spike["origin_decisions"][18].per_hypothesis["H0_full"].alarm_active is True
    assert all(d.per_hypothesis["H0_full"].retained for d in res_spike["origin_decisions"])

    # Sustained 3+ step excursion at steps 20..24 excludes H0_full while retaining H_omit_Tcw_returnPipe!
    sust_df = df.copy(deep=True)
    sust_df.loc[20:24, "Tcw_returnPipe"] += 15.0
    res_sust = run_causal_episode_monitor(sust_df, specs[eid], **kwargs)
    assert res_sust["origin_decisions"][20].per_hypothesis["H0_full"].retained is False
    assert res_sust["origin_decisions"][20].per_hypothesis["H0_full"].plausibility_status == "INCOMPATIBLE"
    assert res_sust["origin_decisions"][20].per_hypothesis["H_omit_Tcw_returnPipe"].retained is True

    # Physics prerequisites return UNAVAILABLE when missing/low flow and skip suspect sensor
    row = df.iloc[10].to_dict()
    row["VolumeFlowRate_cw"] = 0.0
    p_unavail = evaluate_physics_checks(row, omit_sensor=None, physics_cfg=c09_env["cfg"]["physics_checks"])
    assert "PHYS_ENERGY_BALANCE_UNAVAILABLE" in p_unavail
    p_skip = evaluate_physics_checks(row, omit_sensor="Tcw_returnPipe", physics_cfg=c09_env["cfg"]["physics_checks"])
    assert "PHYS_CONDENSER_DIRECTION_SKIPPED_SUSPECT" in p_skip


def test_c09_end_to_end_synthetic_determinism_and_verify(c09_env, tmp_path: Path) -> None:
    out_a = tmp_path / "c09_run_a"
    out_b = tmp_path / "c09_run_b"
    agg_a = run_c09(bank_dir=c09_env["bank_dir"], out_dir=out_a, synthetic=True)
    agg_b = run_c09(bank_dir=c09_env["bank_dir"], out_dir=out_b, synthetic=True)

    assert agg_a["evidence_tier"] == "SYNTHETIC_ONLY"
    assert agg_a["governance"]["gate_a_status"] == "BLOCKED"
    assert agg_a["clean_tune"]["total_origins"] == 4560
    assert agg_a["clean_tune"]["total_source_windows"] == 8
    assert agg_a["clean_tune"]["exclusions"]["h0_excluded_origins"]["num"] == 0
    assert len(agg_a["fixture_summaries"]) == 10
    assert agg_a["rules_sha256"] == agg_b["rules_sha256"]

    cmp_res = compare_runs(out_a, out_b)
    assert cmp_res["reproducible"] is True
    assert cmp_res["mismatches"] == []

    # Verify config/rules hash tampering fails loudly
    import shutil

    tampered_dir = tmp_path / "c09_tampered"
    shutil.copytree(out_a, tampered_dir)
    rules_path = tampered_dir / "rules_manifest.json"
    rp = json.loads(rules_path.read_text(encoding="utf-8"))
    rp["rules_sha256"] = "0" * 64
    rules_path.write_text(json.dumps(rp), encoding="utf-8")
    with pytest.raises(ValueError, match="rules_sha256 mismatch"):
        verify_single_run(tampered_dir)


def test_c09_reject_unfrozen_rule_change(tmp_path):
    path = tmp_path / "changed.yaml"
    path.write_text(Path("configs/c09.yaml").read_text().replace("persistence_steps: 3", "persistence_steps: 1"))
    with pytest.raises(MonitorConfigError):
        load_c09_config(path)


def test_c09_pending_command_alignment(c09_env):
    eid = c09_env["train_ids"][0]
    ctx = dict(episode_id=eid, source_window_id=c09_env["specs"][eid]["source_window_id"])
    mon = CausalConsistencyMonitor(**{k: c09_env[k] for k in ("bank", "support_models", "rules", "cfg")})
    rows = c09_env["frames"][eid].iloc[:4].to_dict("records")
    for scheduled, expected in [(None, "PENDING_STARTUP"), (rows[3][COMMAND]+0.001, "UNAVAILABLE_MISMATCH")]:
        mon.reset(**ctx)
        for row in rows[:3]:
            mon.observe_step(row, **ctx, next_logged_action_k=scheduled)
        step = mon.observe_step(rows[3], **ctx)
        assert all(e.evidence_availability == expected for e in step["evidence_by_h"].values())


def test_c09_logs_reject_malformed_flags_and_keys():
    from experiments.c09_verify import _reconstruct
    key = dict(episode_id="ep", source_window_id="w", split="tune", origin_s=0, target_s=300)
    decisions = pd.DataFrame([dict(**key, common_low_supported=True, common_high_supported=True,
        common_any_supported=True, common_both_supported=True, abstention_signal=False,
        h0_excluded=False, any_alarm_active=False, ambiguity=True, retained_count=8,
        manager_outcome="BOTH_CANDIDATES_SUPPORTED")])
    reasons = pd.DataFrame([dict(**key, hypothesis=h, low_supported=True, high_supported=True,
        alarm_active=False, retained=True, logged_supported=True, support_unknown=False,
        evidence_availability="VALID", plausibility_status="PLAUSIBLE_SUPPORTED") for h in HYPOTHESES])
    _reconstruct(decisions, reasons)
    for bad in (reasons.assign(low_supported="False"), reasons.assign(high_supported=np.nan),
                reasons.assign(source_window_id="wrong"), pd.concat([reasons, reasons.iloc[:1]])):
        with pytest.raises(ValueError):
            _reconstruct(decisions, bad)
