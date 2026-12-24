"""Unit and regression tests for C10A Phase D hydraulic coupling infrastructure."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from experiments.c10a_hydraulic_audit import build_pilot_plan, run_audit
from experiments.c10a_hydraulic_pilot import _check_mlp_domain, run_pilot
from experiments.c10a_hydraulic_verify import analyze_paired, compare_runs, verify_run
from plant.hydraulic_head import (
    CHILLER_KEYS,
    CT_VALVE_KEYS,
    HEX_VALVE_KEYS,
    PINNED_MLP_SHA256,
    POWER_OUTPUT_KEYS,
    DynamicHeadController,
    HeadMLPParams,
    HydraulicError,
    ModelUnavailableError,
    NegativeDeltaTError,
    ZeroDeltaTError,
    compute_component_counts,
    compute_mcw_kg_s,
    extract_head_mlp_safely,
    mcw_to_head_input,
)


def _synthetic_mlp_params() -> HeadMLPParams:
    """Deterministic small-value synthetic 4->64->64->1 ReLU MLP for exact arithmetic tests."""
    w0 = np.zeros((64, 4), dtype=np.float32)
    w0[0, :] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    b0 = np.zeros((64,), dtype=np.float32)
    b0[0] = -0.5

    w1 = np.zeros((64, 64), dtype=np.float32)
    w1[0, 0] = 2.0
    b1 = np.zeros((64,), dtype=np.float32)

    w2 = np.zeros((1, 64), dtype=np.float32)
    w2[0, 0] = 0.5
    b2 = np.array([0.1], dtype=np.float32)

    return HeadMLPParams(
        w0=w0,
        b0=b0,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        in_min=np.array([0.0, 0.0, 2.0, 0.1], dtype=np.float32),
        in_max=np.array([4.0, 6.0, 12.0, 0.6], dtype=np.float32),
        out_low=5.0,
        out_high=25.0,
        source_sha256="synthetic_test_only",
    )


def _sample_plant_inputs(**overrides: float) -> dict[str, float]:
    d: dict[str, float] = {k: 0.0 for k in (*CHILLER_KEYS, *HEX_VALVE_KEYS, *CT_VALVE_KEYS)}
    d["CHI03"] = 1.0
    d["CHI03_CW3"] = 1.0
    d["U_CT1"] = 1.0
    d["U_CT2"] = 1.0
    d["Tchws_set_CHI"] = 286.15
    d.update(overrides)
    return d


def _sample_raw_power(p1: float = 500000.0) -> dict[str, float]:
    d = {k: 0.0 for k in POWER_OUTPUT_KEYS}
    d["Pchi1"] = p1
    return d


def test_mcw_hand_calculated_and_unit_conversion() -> None:
    # Mcw = 120 + 420000 / (4200 * (292.15 - 286.15)) = 120 + 100 / 6 = 136.666666...
    mcw = compute_mcw_kg_s(120.0, 420000.0, 292.15, 286.15)
    assert math.isclose(mcw, 120.0 + 100.0 / 6.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(mcw_to_head_input(mcw), mcw / 1000.0, rel_tol=0.0, abs_tol=1e-15)


def test_mcw_zero_vs_negative_delta_t() -> None:
    with pytest.raises(ZeroDeltaTError):
        compute_mcw_kg_s(120.0, 100000.0, 286.15, 286.15)
    with pytest.raises(NegativeDeltaTError):
        compute_mcw_kg_s(120.0, 100000.0, 285.00, 286.15)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True, "abc"])
def test_non_finite_and_invalid_inputs_rejected(bad: object) -> None:
    with pytest.raises(HydraulicError):
        compute_mcw_kg_s(bad, 0.0, 292.15, 286.15)  # type: ignore[arg-type]
    with pytest.raises(HydraulicError):
        compute_mcw_kg_s(120.0, bad, 292.15, 286.15)  # type: ignore[arg-type]


def test_component_counts_match_upstream() -> None:
    inputs = _sample_plant_inputs(CHI01=1.0, CHI03=1.0, CHI01_CW3=0.0, CHI03_CW3=1.0, U_CT1=1.0, U_CT2=1.0, U_CT3=1.0)
    assert compute_component_counts(inputs) == (2.0, 1.0, 6.0)
    inputs_missing = dict(inputs)
    del inputs_missing["U_CT6"]
    with pytest.raises(HydraulicError):
        compute_component_counts(inputs_missing)


def test_synthetic_mlp_exact_arithmetic_and_determinism() -> None:
    params = _synthetic_mlp_params()
    # x = [2, 3, 7, 0.35] -> x_norm = [0.5, 0.5, 0.5, 0.5]
    # h1[0] = relu(0.5*(1+2+3+4) - 0.5) = 4.5
    # h2[0] = relu(2.0 * 4.5) = 9.0
    # y_norm = 0.5 * 9.0 + 0.1 = 4.6
    # y = 4.6 * (25 - 5) + 5 = 97.0
    y1 = params.predict(2.0, 3.0, 7.0, 0.35)
    y2 = params.predict(2.0, 3.0, 7.0, 0.35)
    assert y1 == y2
    assert math.isclose(y1, 97.0, rel_tol=0.0, abs_tol=1e-4)


def test_missing_model_and_invalid_checksum(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailableError):
        DynamicHeadController(mode="dynamic_head", params=None)
    with pytest.raises(ModelUnavailableError):
        HeadMLPParams.load_npz(tmp_path / "missing.npz")
    fake = tmp_path / "fake.pth"
    fake.write_bytes(b"not-a-valid-model")
    with pytest.raises(ModelUnavailableError):
        extract_head_mlp_safely(fake, expected_sha256="0" * 64)


def test_recorded_mode_backward_compat_and_override_precedence() -> None:
    ctrl = DynamicHeadController(mode="recorded_head", params=None)
    res = ctrl.resolve_head_required(
        inputs=_sample_plant_inputs(),
        disturbance={"Mchw": 120.0, "Tchw_r": 292.15},
        recorded_head_m=15.8,
    )
    assert res == 15.8
    # Explicit override always wins even in dynamic mode
    dyn = DynamicHeadController(mode="dynamic_head", params=_synthetic_mlp_params())
    assert dyn.resolve_head_required(
        inputs=_sample_plant_inputs(),
        disturbance={"Mchw": 120.0, "Tchw_r": 292.15},
        recorded_head_m=15.8,
        explicit_head_override_m=22.5,
    ) == 22.5


def test_dynamic_head_uses_previous_step_power_causally() -> None:
    params = _synthetic_mlp_params()
    ctrl = DynamicHeadController(mode="dynamic_head", params=params)
    assert ctrl.prev_p_chillers_sum_w == 0.0
    h0 = ctrl.resolve_head_required(
        inputs=_sample_plant_inputs(),
        disturbance={"Mchw": 120.0, "Tchw_r": 292.15},
        recorded_head_m=15.8,
    )
    ctrl.update_power_from_evaluator(_sample_raw_power(500000.0))
    assert ctrl.prev_p_chillers_sum_w == 500000.0
    h1 = ctrl.resolve_head_required(
        inputs=_sample_plant_inputs(),
        disturbance={"Mchw": 120.0, "Tchw_r": 292.15},
        recorded_head_m=15.8,
    )
    assert h1 > h0  # positive power increases Mcw -> increases synthetic MLP output
    # Return value is a pure scalar float (never leaks raw power dict)
    assert type(h1) is float
    ctrl.reset()
    assert ctrl.prev_p_chillers_sum_w == 0.0


def test_protected_window_rejected_in_pilot_plan() -> None:
    cfg = yaml.safe_load(Path("configs/c10a_hydraulic.yaml").read_text())
    cfg_bad = dict(cfg)
    cfg_bad["pilot_windows_train_only"] = ["fresh_chi1_7927500"]
    with pytest.raises(ValueError, match="Protected window"):
        build_pilot_plan(cfg_bad)


def test_audit_cli_non_overwrite_and_evidence_tier(tmp_path: Path) -> None:
    out = tmp_path / "audit_out"
    # Run with a config pointing NPZ export into tmp_path so repo artifacts stay untouched
    cfg = yaml.safe_load(Path("configs/c10a_hydraulic.yaml").read_text())
    cfg["upstream_model"]["exported_local_npz"] = str(tmp_path / "head_mlp_params.npz")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    report = run_audit(out, cfg_path)
    assert report["evidence_tier"] == "ALGEBRAIC_AND_SAFE_EXTRACTION_AUDIT_NO_FMU"
    assert report["fmu_executions"] == 0
    assert report["protected_csvs_opened"] == 0
    assert report["model_extraction"]["torch_load_used"] is False
    assert report["model_extraction"]["pickle_load_used"] is False
    assert (out / "hydraulic_audit.json").is_file()
    loaded = json.loads((out / "hydraulic_audit.json").read_text())
    assert loaded["pilot_plan"]["evidence_tier"] == "PLANNED_REAL_FMU_PILOT"

    with pytest.raises(FileExistsError):
        run_audit(out, cfg_path)


@pytest.mark.parametrize(
    ("inputs", "expected_m"),
    [
        ((1, 0, 2, 0.13), 15.80241396956328),
        ((1, 0, 6, 0.16), 18.333194267588233),
        ((1, 0, 10, 0.25), 24.753967589470818),
    ],
)
def test_upstream_mlp_reference_cases(inputs: tuple[float, ...], expected_m: float) -> None:
    npz_path = Path("artifacts/c10a_hydraulic/head_mlp_params.npz")
    if not npz_path.is_file():
        pytest.skip("Local gitignored upstream NPZ not extracted")
    params = HeadMLPParams.load_npz(npz_path, expected_source_sha256=PINNED_MLP_SHA256)
    pred = params.predict(*inputs)
    assert abs(pred - expected_m) <= 1e-4


def test_mlp_ood_detection_no_silent_clipping() -> None:
    params = _synthetic_mlp_params()
    ood = _check_mlp_domain(params, 5.0, 0.0, 2.0, 0.05)
    assert len(ood) == 2
    assert "chiller_count" in ood[0]
    assert "mcw_m3s" in ood[1]
    assert _check_mlp_domain(params, 1.0, 0.0, 2.0, 0.2) == []


def test_pilot_requires_authorization_for_real_and_supports_dry_run(tmp_path: Path) -> None:
    cfg = Path("configs/c10a_hydraulic.yaml")
    with pytest.raises(PermissionError, match="authorize-alpha-dev"):
        run_pilot(alpha=Path("upstream/alpha"), config=cfg, out=tmp_path / "r1", dry_run=False, synthetic=False)
    res = run_pilot(alpha=None, config=cfg, out=tmp_path / "dry", dry_run=True, synthetic=False)
    assert res["status"] == "DRY_RUN"
    assert res["planned_episodes"] == 24


def test_pilot_synthetic_pair_verify_and_analyze(tmp_path: Path) -> None:
    cfg = Path("configs/c10a_hydraulic.yaml")
    r1 = tmp_path / "syn1"
    r2 = tmp_path / "syn2"
    run_pilot(alpha=None, config=cfg, out=r1, synthetic=True, window_id=["exp_chi1_4644300"], progress_every_steps=0)
    run_pilot(alpha=None, config=cfg, out=r2, synthetic=True, window_id=["exp_chi1_4644300"], progress_every_steps=0)

    v1 = verify_run(r1, config_path=cfg)
    assert v1["all_checks_passed"] is True, v1["errors"]
    assert v1["checked_episodes"] == 4
    assert v1["evidence_tier"] == "SYNTHETIC_SOFTWARE_TEST_ONLY"

    cmp_res = compare_runs(r1, r2)
    assert cmp_res["reproducible"] is True, cmp_res["mismatches"]
    assert cmp_res["compared_episodes"] == 4

    analysis = analyze_paired(r1)
    assert analysis["scope"] == "TRAINING_DOMAIN_SIMULATOR_FIDELITY_DIAGNOSTIC_ONLY"
    assert analysis["generalization_claim"] is False
    assert analysis["pairs"]["AB_nominal"]["n_paired_windows"] == 1
    assert analysis["pairs"]["CD_seeded"]["n_paired_windows"] == 1

    with pytest.raises(FileExistsError):
        run_pilot(alpha=None, config=cfg, out=r1, synthetic=True, window_id=["exp_chi1_4644300"])


def test_pilot_preloads_full_episode_horizon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import experiments.c10a_hydraulic_pilot as pilot_mod

    seen_preload: list[int] = []
    orig_cls = pilot_mod.SyntheticPlantAdapter

    class SpyAdapter(orig_cls):
        def reset(self, start_time: float = 300.0, warmup: bool = True, preload_steps: int = 3) -> dict[str, float]:
            seen_preload.append(int(preload_steps))
            return super().reset(start_time=start_time, warmup=warmup, preload_steps=preload_steps)

    monkeypatch.setattr(pilot_mod, "SyntheticPlantAdapter", SpyAdapter)
    run_pilot(
        alpha=None,
        config=Path("configs/c10a_hydraulic.yaml"),
        out=tmp_path / "spy",
        synthetic=True,
        window_id=["exp_chi1_4644300"],
        condition=["A_recorded_nominal"],
        progress_every_steps=0,
    )
    assert seen_preload == [288]


def test_exhaustive_grid_audit_matches_reference_invariants() -> None:
    from experiments.c10a_feasibility import compute_exhaustive_grid_audit

    csv_path = Path("upstream/alpha/Resources/Initialization_actions.csv")
    if not csv_path.is_file():
        pytest.skip("Upstream Initialization_actions.csv unavailable")
    rep = compute_exhaustive_grid_audit(csv_path)
    assert rep["protected_csvs_opened"] == 0
    assert rep["fmu_executions"] == 0
    assert rep["unused_single_chiller_starts"] == 13059
    assert rep["max_unused_non_overlapping_variable_offset"] == 58
    assert rep["best_fixed_offset_max_unused"] == 38
    assert rep["unused_chronological_after_tune"] == 18
    assert rep["chronological_candidates_incl_existing_cal"] == 27
    assert rep["chronological_shortfall_clean_only"] == 13


def test_full_analysis_stats_and_no_evaluator_leakage() -> None:
    from experiments.c10a_full_analysis import _stats, _to_c05_obs_frame
    import pandas as pd

    st = _stats(np.array([-2.0, 0.0, 2.0, 4.0]))
    assert st["mae"] == 2.0
    assert st["signed_bias"] == 1.0
    assert math.isclose(st["max_abs"], 4.0)

    df = pd.DataFrame({
        "step_idx": [0], "action_time_s": [0.0], "obs_time_s": [300.0],
        "source_window_id": ["w"], "schedule_mode": ["nominal"],
        "Tchws_set_CHI_commanded": [286.15], "Tchws_set_CHI_applied": [286.15],
        "Tchw_supply": [286.15], "Tcw_supply": [299.0], "Tcw_returnPipe": [305.0],
        "VolumeFlowRate_cw": [0.13], "Twb_outside": [290.0], "Mchw": [120.0],
        "Tchw_r": [292.0], "P_chillers_sum": [350000.0], "Pchi1": [350000.0],
    })
    clean = _to_c05_obs_frame(df)
    assert "P_chillers_sum" not in clean.columns
    assert "Pchi1" not in clean.columns
