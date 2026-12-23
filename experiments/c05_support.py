"""C05 development-only support diagnostic. Writes aggregate counts, never labels."""

from collections import defaultdict
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from experiments.c05_split import checked, digest, MANIFEST
from experiments.generate import CANDIDATE_SETPOINTS_K, OBSERVATION_FIELDS
from models.features import SUBSETS, Preprocessor, build_episode

ROOT = Path("artifacts/c04_expanded_01_resumed")
VERIFY = Path("artifacts/c04_expanded_partial_verify.json")


def verified_frames(root, report_path):
    """Use a C04 owner's verification report and observation digests only."""
    import hashlib

    contract, specs, _ = checked()
    report = json.loads(report_path.read_text())
    runtime = json.loads((root / "runtime.json").read_text())
    batch = report["batches"]["run_dir"]
    sha = digest(MANIFEST)
    if not (
        report["all_checks_passed"] is True
        and report["manifest_sha256"] == sha
        and batch["passed"] is True
        and not batch["errors"]
        and batch["partial_accounting_verified"] is True
        and batch["episode_count"] == 89
        and batch["failed_episode_count"] == 7
        and batch["pending_episode_count"] == 0
        and batch["total_measured_steps"] == 25632
        and batch["total_wall_clock_seconds"] == runtime["total_wall_clock_seconds"]
    ):
        raise ValueError("unverified C04 partial batch")
    for source in (runtime, batch):
        if (
            source["episode_manifest_sha256"] != sha
            or source["execution_mode"] != "alpha_fmu"
            or source["alpha_resources_manifest_sha256"]
            != digest(Path("data/alpha_resources.json"))
            or source["status"] != "PARTIAL"
            or source["alpha_revision"] != "1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2"
        ):
            raise ValueError("C04 provenance mismatch")
    expected = sorted([*specs, *contract["excluded"]["unpaired_successful_trajectories"]])
    if (
        sorted(ep["episode_id"] for ep in runtime["episodes"]) != expected
        or sorted(ep["episode_id"] for ep in runtime["failed_episodes"])
        != sorted(contract["excluded"]["failed_trajectories"])
        or runtime["pending_episodes"]
    ):
        raise ValueError("episode accounting mismatch")
    metadata = {ep["episode_id"]: ep for ep in runtime["episodes"]}
    frames = {}
    for eid, spec in specs.items():
        meta = metadata[eid]
        rel = f"observations/{eid}.csv"
        path = root / rel
        if (
            meta["observation_file"] != rel
            or path.resolve() != root.resolve() / rel
            or meta["source_window_id"] != spec["source_window_id"]
            or meta["schedule_mode"] != spec["schedule_mode"]
            or meta["all_fmi_ok"] is not True
            or meta["steps"] != 288
        ):
            raise ValueError(f"invalid observation metadata for {eid}")
        data = path.read_bytes()
        if (
            len(data) != meta["observation_bytes"]
            or hashlib.sha256(data).hexdigest() != meta["observation_sha256"]
        ):
            raise ValueError(f"corrupt observation {eid}")
        frame = pd.read_csv(io.BytesIO(data))
        if tuple(frame.columns) != OBSERVATION_FIELDS:
            raise ValueError(f"unexpected C04 columns in {eid}")
        frames[eid] = frame
    return frames


def joint_reference(x, windows):
    """Window-balanced radius. Never let another seed of the query day be its neighbour."""
    groups = np.unique(windows)
    if len(groups) < 2:
        return None, None
    radii = []
    for group in groups:
        here = windows == group
        distances = cKDTree(x[~here]).query(x[here])[0]
        radii.append(np.quantile(distances, 0.95, method="higher"))
    return cKDTree(x), float(np.quantile(radii, 0.95, method="higher"))


def summarize(frames, specs, windows, subsets=SUBSETS):
    if set(frames) != set(specs):
        raise ValueError("missing or unexpected paired episode")
    rows = []
    for subset in subsets:
        batches = [build_episode(frames[k], k, specs[k], subset) for k in sorted(specs)]
        train = [b for b in batches if specs[b.episode_id]["split"] == "train"]
        scaler = Preprocessor.fit(train, specs)
        # Physical features only. Masks never turn invalid histories into support.
        columns = [
            c
            for c in scaler.center.index
            if not c.endswith(("_valid", "_missing")) and c != "candidate_k"
        ]
        x = np.vstack([scaler.transform(b.x)[columns].to_numpy() for b in batches])
        valid = np.concatenate([b.x[columns].notna().all(axis=1).to_numpy() for b in batches])
        actions = np.concatenate([b.x.candidate_k.to_numpy() for b in batches])
        ids = np.concatenate([np.repeat(b.window, len(b.x)) for b in batches])
        fitting = np.concatenate(
            [np.repeat(specs[b.episode_id]["split"] == "train", len(b.x)) for b in batches]
        )
        offset = np.cumsum([0] + [len(b.x) for b in batches])
        for action in sorted(set(actions) | set(CANDIDATE_SETPOINTS_K)):
            match = actions == action
            ref = fitting & valid & match
            sources = set(ids[ref])
            patterns = count_by_window(sources, windows)
            tree, radius = joint_reference(x[ref], ids[ref])
            if sources:
                lower, upper = x[ref].min(0), x[ref].max(0)
            for i, b in enumerate(batches):
                spec = specs[b.episode_id]
                win = windows[b.window]
                span = slice(offset[i], offset[i + 1])
                take = match[span] & valid[span]
                points = x[span][take]
                row = dict(
                    subset=subset,
                    action_k=float(action),
                    split=spec["split"],
                    source_window_id=b.window,
                    schedule=spec["schedule_mode"],
                    start_time_s=spec["start_time_s"],
                    chiller=win["chiller_pattern"],
                    regime=win["regime_group"],
                    logged=int(match[span].sum()),
                    valid=int(take.sum()),
                    training_rows=int(ref.sum()),
                    training_windows=len(sources),
                    radius=radius,
                    same_chiller_windows=patterns[0].get(win["chiller_pattern"], 0),
                    same_regime_windows=patterns[1].get(win["regime_group"], 0),
                )
                if spec["split"] != "train":
                    row["supported"] = 0
                    row["unsupported"] = row["logged"]
                    if sources:
                        outside = (points < lower) | (points > upper)
                        row["outside_range"] = int(outside.any(axis=1).sum())
                        row["violations_by_feature"] = {
                            c: int(n) for c, n in zip(columns, outside.sum(axis=0)) if n
                        }
                        if tree is not None and len(points):
                            far = tree.query(points)[0] > radius
                            row["outside_joint"] = int(far.sum())
                            row["supported"] = int((~far & ~outside.any(axis=1)).sum())
                            row["unsupported"] -= row["supported"]
                rows.append(row)
    return rows


def count_by_window(sources, windows):
    from collections import Counter

    return tuple(
        Counter(windows[w][key] for w in sources) for key in ("chiller_pattern", "regime_group")
    )


def totals(rows):
    """Distinct source counts across both schedules, retaining every aligned row."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["subset"], row["split"], row["action_k"]].append(row)
    result = []
    for (subset, part, action), group in sorted(groups.items()):
        item = dict(
            subset=subset, split=part, action_k=action, candidate=action in CANDIDATE_SETPOINTS_K
        )
        for key in (
            ["logged", "valid"]
            if part == "train"
            else ["logged", "valid", "supported", "unsupported", "outside_range", "outside_joint"]
        ):
            measured = [r for r in group if key in r]
            item[key] = sum(r[key] for r in measured) if measured else None
            item[key + "_windows"] = (
                len({r["source_window_id"] for r in measured if r[key]}) if measured else None
            )
        result.append(item)
    return result


def main():
    contract, specs, windows = checked()
    if not VERIFY.is_file() or not (ROOT / "runtime.json").is_file():
        raise SystemExit(f"NOT RUN: authorized {VERIFY} and {ROOT}/runtime.json required")
    frames = verified_frames(ROOT, VERIFY)
    rows = summarize(frames, specs, windows)
    output = Path("artifacts/c05/support.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            dict(
                split_sha256=contract["sha256"],
                runtime_sha256=digest(ROOT / "runtime.json"),
                report_sha256=digest(VERIFY),
                totals=totals(rows),
                rows=rows,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(output, digest(output))


if __name__ == "__main__":
    main()
