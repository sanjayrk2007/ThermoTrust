"""C08 fixed eight-member development audit. No control or calibration."""

import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.c05_split import checked, digest
from experiments.c05_support import joint_reference
from experiments.c06_diagnostics import (
    load_verified_dev_frames,
    DEFAULT_C04_ROOT,
    DEFAULT_C04_VERIFY,
)
from experiments.gate_a_feasibility import (
    compute_common_action_intersection,
    compute_subset_row_level_support,
)
from experiments.c08_metrics import aligned, evaluate, disagreement, robustness
from models.features import SUBSETS, TARGETS
from models.predictor import CANDIDATE_ACTIONS_K
from models.subsets import FULL, CONFIG, config, episodes, fit_member, reload_member, save_member


def write(out, name, data):
    (out / (name + ".json")).write_text(
        json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )


def inputs(specs, cfg, synthetic):
    allowed = sorted(k for k, s in specs.items() if s["split"] in ("train", "tune"))
    if synthetic:
        from models.quality_fixtures import _synthetic_frame_for_spec

        frames = {
            k: _synthetic_frame_for_spec(specs[k], seed=cfg["synthetic_seed"] + i)
            for i, k in enumerate(allowed)
        }
        provenance = dict(execution_mode="SYNTHETIC_ONLY")
    else:
        if not DEFAULT_C04_VERIFY.exists() or not (DEFAULT_C04_ROOT / "runtime.json").exists():
            raise FileNotFoundError(
                "PENDING_SANJAY_LOCAL_EXECUTION: original C04 runtime, verification and train/tune CSVs needed"
            )
        frames, provenance = load_verified_dev_frames()
        pins = yaml.safe_load(Path("handoffs/C07.yaml").read_text())["input_provenance_sha256"]
        if (
            provenance["c04_runtime_sha256"] != pins["c04_runtime_json"]
            or provenance["c04_verify_report_sha256"] != pins["c04_verify_report"]
        ):
            raise ValueError("C07 batch provenance mismatch")
        provenance["loaded_splits"] = sorted(provenance["loaded_splits"])
    if sorted(frames) != allowed:
        raise ValueError("unexpected development membership")
    return frames, provenance


def forecast(model, batch, frames):
    result = []
    for ep in batch:
        pred = model.predict(ep.x)
        candidates = model.predict_candidates(ep.x)
        row = pd.DataFrame(
            dict(
                episode_id=ep.episode_id,
                source_window_id=ep.window,
                origin_s=ep.x.index.to_numpy(float),
                target_s=ep.y.index.to_numpy(float),
                logged_action_k=ep.x.candidate_k.to_numpy(),
            )
        )
        for t in TARGETS:
            row[t] = pred[t].to_numpy()
            row[t + "_truth"] = ep.y[t].to_numpy()
            row[t + "_persist"] = frames[ep.episode_id][t].iloc[2:-1].to_numpy()
            for label, action in zip(("low", "high"), CANDIDATE_ACTIONS_K):
                row[t + "_" + label] = candidates[action][t].to_numpy()
        result.append(row)
    return aligned(pd.concat(result))


def diagnose(train, tune, prep, support):
    """Decompose frozen support failures and retain the four-key alignment."""
    cols = [
        c
        for c in prep.center.index
        if c != "candidate_k" and not c.endswith(("_missing", "_valid"))
    ]
    x = pd.concat([prep.transform(ep.x)[cols].where(ep.x[cols].notna()) for ep in train]).to_numpy()
    ids = np.repeat([ep.window for ep in train], [len(ep.x) for ep in train])
    act = np.concatenate([ep.x.candidate_k.values for ep in train])
    z = pd.concat([prep.transform(ep.x)[cols].where(ep.x[cols].notna()) for ep in tune])
    z.index = pd.MultiIndex.from_tuples(
        [
            (ep.episode_id, ep.window, float(o), float(t))
            for ep in tune
            for o, t in zip(ep.x.index, ep.y.index)
        ],
        names=support.index.names,
    )
    z = z.loc[support.index].to_numpy()
    diagnostics = {}
    for name, k in zip(("low", "high"), CANDIDATE_ACTIONS_K):
        m = (act == k) & np.isfinite(x).all(1)
        tree, radius = joint_reference(x[m], ids[m])
        valid = np.isfinite(z).all(1)
        detail = dict(
            training_rows=int(m.sum()), windows=len(set(ids[m])), radius=radius, by_window={}
        )
        if tree is not None:
            outside = (z < x[m].min(0)) | (z > x[m].max(0))
            far = np.zeros(len(z), bool)
            far[valid] = tree.query(z[valid])[0] > radius
            box = outside.any(1)
            np.testing.assert_array_equal(valid & ~box & ~far, support[name + "_supported"])
            support[name + "_reason_code"] = np.select(
                [~valid, box & far, box, far],
                ["invalid", "range_and_distance", "range", "distance"],
                default="supported",
            )
            for w, idx in support.groupby(level="source_window_id").indices.items():
                detail["by_window"][w] = dict(
                    reasons=support[name + "_reason_code"].iloc[idx].value_counts().to_dict(),
                    range_violations={c: int(v) for c, v in zip(cols, outside[idx].sum(0)) if v},
                )
        else:
            support[name + "_reason_code"] = "no_reference"
        diagnostics[name] = detail
    return diagnostics


def check_reference(metrics, report, cfg):
    prior = yaml.safe_load(Path("handoffs/C07.yaml").read_text())["results"]
    for t in TARGETS:
        ref = prior["ridge_H0_full_selected_mae_k"][t]
        actual = metrics[FULL][t]
        np.testing.assert_allclose(
            [
                actual["mae"],
                actual["rmse"],
                actual["comparisons"]["offline_clean_persistence"]["reference"]["mae"],
            ],
            [ref["tune"], ref["tune_rmse"], prior["persistence_mae_k"][t]["tune"]],
            rtol=0,
            atol=cfg["reference_atol_k"],
        )
    gate = yaml.safe_load(Path("handoffs/gate_A_reassessment.yaml").read_text())["key_results"]
    common = report["common"]
    for key in ("low", "high", "low_only", "high_only", "both", "at_least_one", "neither"):
        if common["common_" + key] != gate["common_" + key + "_8hyp"]:
            raise ValueError("common support discrepancy " + key)
    if sorted(
        w for w, r in common["by_source_window"].items() if r["common_at_least_one"] == 0
    ) != sorted(gate["zero_common_support_windows"]):
        raise ValueError("zero support discrepancy")
    # The frozen per-subset table is available in Markdown only.
    table = Path("paper/evidence/gate_A_feasibility.md").read_text().splitlines()
    for h in SUBSETS:
        (line,) = [line for line in table if line.startswith("| `" + h + "` |")]
        cells = [s.strip(" *`").replace(",", "") for s in line.split("|")]
        expected = [int(cells[3].split("`")[0].split()[0])] + list(map(int, cells[4:7]))
        if [
            report["subsets"][h][key + "_supported"] for key in ("logged", "low", "high", "both")
        ] != expected:
            raise ValueError("support discrepancy " + h)


def run(out, synthetic=False):
    start = time.perf_counter()
    if out.exists():
        raise FileExistsError("choose a fresh output directory")
    contract, specs, windows = checked()
    cfg = config(contract)
    frames, provenance = inputs(specs, cfg, synthetic)
    out.mkdir(parents=True)
    manifest = dict(
        configuration=cfg,
        config_sha256=digest(CONFIG),
        provenance=provenance,
        python=platform.python_version(),
        packages={
            p: version(p)
            for p in ("numpy", "pandas", "scikit-learn", "scipy", "PyYAML", "matplotlib")
        },
        episodes={s: sorted(contract["episode_ids"][s]) for s in ("train", "tune")},
        serialization="C07 JSON + NPZ, models.subsets.load_bank(out)",
        models={},
        preprocessing="train mean imputation and population SD, unit constant scales, unscaled masks",
        forbidden=["Head_required", "evaluator outputs", "derived proxies"],
        ridge_seed=None,
    )
    bank = {}
    predictions = {}
    flags = {}
    report = dict(subsets={}, diagnostics={})
    timings = {}
    for h in SUBSETS:
        tic = time.perf_counter()
        train, tune = [episodes(frames, specs, h, s) for s in ("train", "tune")]
        if [sum(len(ep.x) for ep in part) for part in (train, tune)] != [14820, 4560]:
            raise ValueError("origin count mismatch")
        fitted = fit_member(h, train, specs, cfg)
        entry = save_member(out, fitted)
        manifest["models"][h] = entry
        bank[h] = reload_member(out, h, entry)
        pred = forecast(bank[h], tune, frames)
        for ep in tune:
            np.testing.assert_allclose(
                fitted.predict(ep.x), bank[h].predict(ep.x), rtol=0, atol=cfg["numeric_atol_k"]
            )
        flags[h], report["subsets"][h] = compute_subset_row_level_support(
            train, tune, bank[h].preprocessor, h
        )
        support = aligned(flags[h], pred)
        np.testing.assert_array_equal(pred.logged_action_k, support.logged_action_k)
        report["diagnostics"][h] = diagnose(train, tune, bank[h].preprocessor, support)
        predictions[h] = pred.join(support.drop(columns="logged_action_k"), validate="one_to_one")
        timings[h] = time.perf_counter() - tic
    common, _, summary = compute_common_action_intersection(flags, list(SUBSETS), specs, windows)
    report["common"] = summary
    report["loss_vs_full"] = {
        k: report["subsets"][FULL][k + "_supported"] - summary["common_" + k]
        for k in ("low", "high", "both", "at_least_one")
    }
    for name in ("low", "high"):
        mat = pd.DataFrame({h: p[name + "_supported"] for h, p in predictions.items()})
        unique = mat.sum(axis=1) == len(SUBSETS) - 1
        for h, p in predictions.items():
            veto = p.loc[unique & ~mat[h]]
            report["diagnostics"][h][name]["unique_veto_reasons"] = (
                veto[name + "_reason_code"].value_counts().to_dict()
            )
    aligned(common, predictions[FULL]).to_csv(out / "common.csv")
    metrics, windows_df = evaluate(predictions)
    if not synthetic:
        check_reference(metrics, report, cfg)
    manifest["predecessor_check"] = "SYNTHETIC_ONLY" if synthetic else "PASS"
    fixtures = robustness(bank, frames, specs)
    for name, data in (
        ("model_bank_manifest", manifest),
        ("metrics", metrics),
        ("support_report", report),
        ("robustness_report", fixtures),
        ("prediction_disagreement", disagreement(predictions)),
    ):
        write(out, name, data)
    windows_df.to_csv(out / "per_window_metrics.csv", index=False)
    pd.concat(list(predictions.values())).to_csv(out / "predictions_tune.csv")
    from experiments.c08_figures import render

    render(out)
    write(
        out,
        "runtime",
        dict(seconds=time.perf_counter() - start, member_seconds=timings, synthetic=synthetic),
    )
    print(out, manifest["predecessor_check"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true", help="software checks only")
    args = parser.parse_args()
    run(args.out, args.synthetic)
