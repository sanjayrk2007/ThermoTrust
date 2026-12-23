"""C08 fixed M1 bank. The full schema is also a strict feature allowlist."""

import json
from pathlib import Path

import yaml

from experiments.c05_split import digest, SPLITS, checked
from experiments.gate_a_feasibility import load_and_validate_protocol
from models.features import SENSOR_CHANNELS, SUBSETS, TARGETS, build_episode
from models.predictor import RidgeActionPredictor, PredictorConfig, CANDIDATE_ACTIONS_K

CONFIG = Path("configs/c08.yaml")
QUALITY = Path("data/quality_manifest.yaml")
FULL = "H0_full"


def config(contract):
    cfg = yaml.safe_load(CONFIG.read_text())
    proto = load_and_validate_protocol()
    ds = proto["raw"]["dataset_contract"]
    if not (
        cfg["checkpoint"] == "C08"
        and cfg["model"] == "ridge_arx_linear"
        and cfg["alpha"] == 0.1
        and cfg["fit_intercept"] is True
        and cfg["horizon_s"] == 300
        and cfg["targets"] == list(TARGETS)
        and cfg["actions_k"] == list(CANDIDATE_ACTIONS_K)
        and cfg["split_sha256"] == contract["sha256"] == ds["c05_split_logical_sha256"]
        and digest(SPLITS) == ds["c05_split_physical_sha256"]
        and cfg["quality_sha256"] == digest(QUALITY)
        and cfg["hypotheses"] == list(SUBSETS)
        and (cfg["fit"], cfg["evaluate"], cfg["preprocessing"])
        == ("train", "tune", "C05_Preprocessor")
        and cfg["numeric_atol_k"] == 1e-10
        and cfg["reference_atol_k"] == 1e-6
    ):
        raise ValueError("C08 frozen contract mismatch")
    return cfg


def schema(h):
    return [
        f"{s}_lag{i}{suffix}"
        for s in SENSOR_CHANNELS
        if s != SUBSETS[h]
        for i in range(3)
        for suffix in ("", "_missing", "_valid")
    ] + ["previous_applied_k", "candidate_k"]


def episodes(frames, specs, h, part):
    if part not in ("train", "tune"):
        raise ValueError("protected split")
    return [
        build_episode(frames[k], k, specs[k], h) for k in sorted(specs) if specs[k]["split"] == part
    ]


def fit_member(h, train, specs, cfg):
    if any(list(ep.x) != schema(h) for ep in train):
        raise ValueError("feature allowlist violation")
    return RidgeActionPredictor(PredictorConfig(subset=h, alpha=cfg["alpha"])).fit(
        train, specs, split_sha256=cfg["split_sha256"]
    )


def save_member(out, model):
    h = model.config.subset
    meta = model.save(out / h)
    return dict(
        omitted=SUBSETS[h],
        permitted=schema(h),
        excluded=[c for c in schema(FULL) if c not in schema(h)],
        metadata_sha256=meta["metadata_sha256"],
        arrays_sha256=meta["arrays_sha256"],
    )


def reload_member(out, h, entry):
    folder = out / h
    if (
        entry["omitted"] != SUBSETS[h]
        or entry["permitted"] != schema(h)
        or entry["excluded"] != [c for c in schema(FULL) if c not in schema(h)]
        or digest(folder / "metadata.json") != entry["metadata_sha256"]
        or digest(folder / "arrays.npz") != entry["arrays_sha256"]
    ):
        raise ValueError("bank integrity error")
    model = RidgeActionPredictor.load(folder)
    if (
        model.config != PredictorConfig(subset=h, alpha=0.1)
        or list(model.feature_names) != schema(h)
        or list(model.preprocessor_feature_names) != schema(h)
    ):
        raise ValueError("bank schema mismatch")
    return model


def load_bank(out):
    manifest = json.loads((out / "model_bank_manifest.json").read_text())
    if (
        manifest["config_sha256"] != digest(CONFIG)
        or manifest["configuration"] != yaml.safe_load(CONFIG.read_text())
        or set(manifest["models"]) != set(SUBSETS)
    ):
        raise ValueError("bank configuration mismatch")
    contract, _, _ = checked()
    config(contract)
    if manifest["episodes"] != {s: sorted(contract["episode_ids"][s]) for s in ("train", "tune")}:
        raise ValueError("bank membership mismatch")
    return {h: reload_member(out, h, manifest["models"][h]) for h in SUBSETS}
