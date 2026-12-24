"""C08 software tests. No FMU or real artifact access."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml
from experiments.c05_split import checked
from experiments.c08_metrics import aligned, paired, stats
from experiments.c08_train import inputs, run
from experiments.c08_verify import verify
from experiments.gate_a_feasibility import compute_common_action_intersection
from models.features import SUBSETS, TARGETS, build_episode
from models.predictor import PredictorConfig, RidgeActionPredictor
from models.quality_fixtures import build_leakage_safe_episode
from models.subsets import FULL, config, episodes, fit_member, load_bank, schema


@pytest.fixture(scope="module")
def sample():
    contract, specs, windows = checked()
    cfg = config(contract)
    frames, _ = inputs(specs, cfg, True)
    return specs, windows, cfg, frames


@pytest.fixture(scope="module")
def bank(sample, tmp_path_factory):
    out = tmp_path_factory.mktemp("trial") / "synthetic"
    run(out, True)
    return out, load_bank(out)


@pytest.mark.parametrize("h", list(SUBSETS))
def test_exclusion_and_invariance(h, sample, bank):
    specs, _, cfg, frames = sample
    model = bank[1][h]
    assert list(model.feature_names) == schema(h)
    assert len(model.feature_names) == (65 if h == FULL else 56)
    assert "Head_required" not in model.feature_names
    eid = next(k for k in frames if specs[k]["split"] == "tune")
    base = frames[eid]
    a = build_episode(base, eid, specs[eid], h)
    omit = SUBSETS[h]
    dirty = base.copy()
    if omit:
        assert not any(c.startswith(omit + "_") for c in model.feature_names)
        dirty[omit] = np.arange(len(base)) * 100.0
        dirty.loc[0:40, omit] = np.nan
        dirty[omit + "_valid"] = 0
    b = build_leakage_safe_episode(base, dirty, specs[eid], subset=h)
    pd.testing.assert_frame_equal(a.x, b.x)
    pd.testing.assert_frame_equal(a.y, b.y)
    np.testing.assert_array_equal(model.predict(a.x), model.predict(b.x))
    future = base.copy()
    future.loc[3:, list(TARGETS)] = 0
    changed = build_episode(future, eid, specs[eid], h)
    pd.testing.assert_series_equal(a.x.iloc[0], changed.x.iloc[0])
    low, high = model.predict_candidates(a.x).values()
    assert np.isfinite(low).all().all() and not np.array_equal(low, high)


def test_independent_export_and_fixtures(sample, bank):
    import warnings

    specs, _, cfg, frames = sample
    out, models = bank
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert verify(out, frames, specs, cfg, True) <= cfg["numeric_atol_k"]
    assert not any(
        w.category.__name__ == "Pandas4Warning" or "float_precision" in str(w.message)
        for w in caught
    )
    assert len(models) == 8 and len(list((out / "figures").glob("*.svg"))) == 8
    reports = json.loads((out / "robustness_report.json").read_text())
    assert len(reports) == 10 and {r["split"] for r in reports} == {"train", "tune"}
    for r in reports:
        assert set(r["models"]) == set(SUBSETS)
        if r["oracle"]:
            assert all(v["changed"] == 0 for v in r["models"][r["oracle"]].values())
    m = json.loads((out / "metrics.json").read_text())
    for t in TARGETS:
        assert m["H_omit_" + t][t]["runtime_persistence"] == "UNAVAILABLE"


def test_manifest_integrity(bank, tmp_path):
    payload = json.loads((bank[0] / "model_bank_manifest.json").read_text())
    payload["configuration"]["alpha"] = 99
    (tmp_path / "model_bank_manifest.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="configuration"):
        load_bank(tmp_path)


def test_determinism_and_c07_equivalence(sample, bank):
    specs, _, cfg, frames = sample
    train = episodes(frames, specs, FULL, "train")
    tune = episodes(frames, specs, FULL, "tune")
    direct = RidgeActionPredictor(PredictorConfig(alpha=0.1)).fit(
        train, specs, split_sha256=cfg["split_sha256"]
    )
    for model in (direct, fit_member(FULL, train, specs, cfg)):
        np.testing.assert_allclose(
            model.predict(tune[0].x), bank[1][FULL].predict(tune[0].x), rtol=0, atol=1e-10
        )
    with pytest.raises(ValueError):
        fit_member(FULL, train + [tune[0]], specs, cfg)


def test_protected_membership(sample):
    specs, windows, cfg, frames = sample
    assert len(frames) == 68
    assert all(
        specs[k]["split"] in ("train", "tune")
        and windows[specs[k]["source_window_id"]]["provenance_tag"] == "development_pool"
        for k in frames
    )
    for part in ("calibration", "fresh_reserved"):
        with pytest.raises(ValueError):
            episodes({}, specs, FULL, part)


def test_matched_availability():
    a = [1, -3, np.nan, 4]
    b = [np.nan, 1, 50, -2]
    p = paired(a, b)
    assert stats(a)["availability"] == 0.75
    assert p["n"] == 2 and p["delta_mae"] == 2 and p["candidate"]["bias"] == 0.5
    assert p["candidate"]["rmse"] == pytest.approx(np.sqrt(12.5))
    assert paired([np.nan], [0])["delta_mae"] is None


@pytest.mark.parametrize("bad", ["duplicate", "missing", "different", "null", "integer", "absent"])
def test_support_keys_and_flags(bad):
    df = pd.DataFrame(
        dict(
            episode_id=["a", "a"],
            source_window_id=["w", "w"],
            origin_s=[0.0, 300.0],
            target_s=[300.0, 600.0],
            logged_action_k=[285.95] * 2,
            low_supported=[True, False],
            high_supported=[False, True],
        )
    )
    other = df.iloc[::-1].copy()

    def common():
        return compute_common_action_intersection(
            {"x": df, "y": other},
            ["x", "y"],
            {"a": {"schedule_mode": "nominal"}},
            {"w": {"chiller_pattern": "100000"}},
        )[2]

    assert common()["common_at_least_one"] == 2
    pd.testing.assert_frame_equal(aligned(df), aligned(other))
    if bad == "duplicate":
        other = pd.concat([df, df])
    if bad == "missing":
        other = other.iloc[:1]
    if bad == "different":
        other["target_s"] += 1
    if bad == "null":
        other["low_supported"] = None
    if bad == "integer":
        other["high_supported"] = 1
    if bad == "absent":
        other = other.drop(columns="low_supported")
    with pytest.raises(ValueError):
        common()


def test_registry():
    registry = yaml.safe_load(Path("handoffs/blockers.yaml").read_text())
    md = Path("paper/blocker_registry.md").read_text()
    assert registry["c08_review"]["milestone"] == "M_C08"
    assert registry["c08_review"]["empirical"] in md
    for entry in registry["blockers"]:
        assert entry["id"] in md


def test_real_reference_guard_uses_frozen_reports(sample):
    """Exercise the real-only guard with predecessor records, never as C08 results."""
    from experiments.c08_train import check_reference

    c07 = yaml.safe_load(Path("handoffs/C07.yaml").read_text())["results"]
    gate = yaml.safe_load(Path("handoffs/gate_A_reassessment.yaml").read_text())["key_results"]
    metrics = {FULL: {}}
    for t in TARGETS:
        m = c07["ridge_H0_full_selected_mae_k"][t]
        metrics[FULL][t] = dict(
            mae=m["tune"],
            rmse=m["tune_rmse"],
            comparisons={
                "offline_clean_persistence": {
                    "reference": {"mae": c07["persistence_mae_k"][t]["tune"]}
                }
            },
        )
    common = {
        k.removesuffix("_8hyp"): v
        for k, v in gate.items()
        if k.startswith("common_") and k.endswith("_8hyp")
    }
    common["by_source_window"] = {
        w: {"common_at_least_one": 0} for w in gate["zero_common_support_windows"]
    }
    # Prior counts from paper/evidence/gate_A_feasibility.md, in C05 schema order.
    counts = [
        (410, 2384, 1060, 1060),
        (411, 2411, 1056, 1056),
        (424, 2413, 1104, 1085),
        (410, 2386, 1059, 1059),
        (380, 2313, 795, 785),
        (418, 2384, 1060, 1060),
        (776, 2383, 1059, 1059),
        (785, 3270, 3144, 3144),
    ]
    keys = ["logged_supported", "low_supported", "high_supported", "both_supported"]
    report = dict(common=common, subsets={h: dict(zip(keys, v)) for h, v in zip(SUBSETS, counts)})
    check_reference(metrics, report, sample[2])
    report["subsets"][FULL]["logged_supported"] += 1
    with pytest.raises(ValueError, match="support discrepancy"):
        check_reference(metrics, report, sample[2])
    metrics[FULL][TARGETS[0]]["mae"] += 0.001
    with pytest.raises(AssertionError):
        check_reference(metrics, report, sample[2])


def test_real_loader_rejects_extra_frames(monkeypatch, sample, tmp_path):
    from experiments import c08_train

    specs, _, cfg, frames = sample
    pins = yaml.safe_load(Path("handoffs/C07.yaml").read_text())["input_provenance_sha256"]
    provenance = dict(
        c04_runtime_sha256=pins["c04_runtime_json"],
        c04_verify_report_sha256=pins["c04_verify_report"],
        loaded_splits=["train", "tune"],
    )
    monkeypatch.setattr(c08_train, "DEFAULT_C04_VERIFY", Path("data/splits.yaml"))
    (tmp_path / "runtime.json").touch()
    monkeypatch.setattr(c08_train, "DEFAULT_C04_ROOT", tmp_path)
    monkeypatch.setattr(
        c08_train,
        "load_verified_dev_frames",
        lambda: ({**frames, "fresh_reserved": None}, provenance),
    )
    with pytest.raises(ValueError, match="membership"):
        inputs(specs, cfg, False)


def test_export_integrity_and_synthetic_isolation(bank, sample, tmp_path):
    out, _ = bank
    specs, _, cfg, frames = sample
    with pytest.raises(ValueError, match="tier"):
        verify(out, frames, specs, cfg, False)
    manifest = json.loads((out / "model_bank_manifest.json").read_text())
    manifest["episodes"]["train"].append("unauthorized")
    (tmp_path / "model_bank_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="membership"):
        load_bank(tmp_path)


def test_read_exported_predictions_exact_round_trip(tmp_path):
    import warnings
    from experiments.c08_verify import _read_exported_predictions

    # Values with 17 significant digits known to trigger 1-ULP rounding drift
    # under Pandas 2.x default CSV float parsing (e.g. near 300 K / 286 K).
    values = [
        304.12345678901235,
        298.76543210987656,
        286.14999999999998,
        285.95000000000005,
        300.00000000000006,
        1.0000000000000002,
    ]
    csv_path = tmp_path / "predictions_tune.csv"
    header = "subset,episode_id,source_window_id,origin_s,target_s,logged_action_k,Tcw_returnPipe_truth,Tcw_supply_truth,Tchw_supply_truth\n"
    rows = []
    for i, v in enumerate(values):
        rows.append(
            f"H0_full,ep0,w0,{float(i * 300):.17g},{float((i + 1) * 300):.17g},{v!r},{v!r},{v!r},{v!r}\n"
        )
    # Include missing/NaN entries to confirm missing-value handling is preserved.
    rows.append("H0_full,ep0,w0,1800,2100,285.95,,nan,NaN\n")
    csv_path.write_text(header + "".join(rows))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parsed = _read_exported_predictions(csv_path)
    assert not any(
        w.category.__name__ == "Pandas4Warning" or "float_precision" in str(w.message)
        for w in caught
    )
    for col in ("logged_action_k", "Tcw_returnPipe_truth", "Tcw_supply_truth", "Tchw_supply_truth"):
        assert parsed[col].dtype == np.float64
        np.testing.assert_array_equal(parsed[col].iloc[: len(values)].to_numpy(), values)
    assert np.isnan(parsed["Tcw_returnPipe_truth"].iloc[-1])
    assert np.isnan(parsed["Tcw_supply_truth"].iloc[-1])
    assert np.isnan(parsed["Tchw_supply_truth"].iloc[-1])
    assert parsed["origin_s"].dtype == np.float64
    assert parsed["target_s"].dtype == np.float64
