"""Freeze a metadata-only development contract. No trajectory IO."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import yaml

from experiments.generate import load_episode_manifest, validate_episode_manifest

ELIGIBILITY = Path("data/episode_eligibility_expanded_01.yaml")
MANIFEST = Path("data/episode_manifest_expanded.yaml")
SPLITS = Path("data/splits.yaml")
PARTS = ("train", "tune", "calibration")
DESIGNS = {"quarter_boundary": (26, 34), "earlier": (22, 30), "later": (29, 35)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    if digest(ELIGIBILITY) != "cc7fa77d589d656b0e4cf7dfa847ee2d6c8e934f00feff9aa1561b28b7c814b1":
        raise ValueError("eligibility changed: review before refreezing")
    e = yaml.safe_load(ELIGIBILITY.read_text())
    if digest(MANIFEST) != e["source_manifest_sha256"]:
        raise ValueError("expanded manifest changed")
    v = validate_episode_manifest(load_episode_manifest(MANIFEST))
    windows = v["source_windows"]
    episodes = {ep["episode_id"]: ep for ep in v["episodes"]}
    active = {ep["source_window_id"] for ep in episodes.values()}
    if any({x["window_a"], x["window_b"]} & active for x in v["warmup_overlaps"]):
        raise ValueError("warmup overlap")
    groups = e["window_groups"]
    paired = set(groups["complete_pair_windows"])
    pilots = set(groups["previously_explored_dev_only_windows"])
    if pilots != {w for w in active if windows[w]["previously_explored_in_c04_pilot"]}:
        raise ValueError("pilot disagreement")
    if not pilots <= paired or len(paired) != 43:
        raise ValueError("pair inventory")
    members = set()
    for w in paired:
        for suffix, mode in (("nominal", "nominal"), ("seeded_0", "seeded_bounded")):
            eid = f"{w}__{suffix}"
            ep = episodes[eid]
            if (ep["source_window_id"], ep["schedule_mode"], ep["steps"]) != (w, mode, 288):
                raise ValueError("episode mismatch")
            members.add(eid)
    excluded = e["episode_groups"]
    all_ids = (
        list(members)
        + excluded["failed_trajectories"]
        + excluded["unpaired_successful_trajectories"]
    )
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(episodes):
        raise ValueError("incomplete accounting")
    return e, windows, sorted(paired, key=lambda w: windows[w]["start_time_s"])


def partition(ids, design):
    a, b = DESIGNS[design]
    return dict(zip(PARTS, (ids[:a], ids[a:b], ids[b:])))


def freeze():
    e, windows, ids = inventory()
    groups = partition(ids, "quarter_boundary")
    pilots = e["window_groups"]["previously_explored_dev_only_windows"]
    if not set(pilots) <= set(groups["train"]):
        raise ValueError("pilot held out")
    specs = {}
    for part, members in groups.items():
        for w in members:
            for suffix, mode in (("nominal", "nominal"), ("seeded_0", "seeded_bounded")):
                eid = f"{w}__{suffix}"
                specs[eid] = dict(
                    episode_id=eid,
                    source_window_id=w,
                    schedule_mode=mode,
                    split=part,
                    start_time_s=windows[w]["start_time_s"],
                )
    contract = dict(
        checkpoint="C05",
        version=1,
        gate_a="BLOCKED",
        upstream_permission="UNCONFIRMED",
        final_evaluation="PENDING",
        inputs={p.as_posix(): digest(p) for p in (ELIGIBILITY, MANIFEST, Path("data/sensors.yaml"))},
        coverage=0.95,
        minimum_independent_per_group=40,
        independence_verified=False,
        train_only=pilots,
        protected=sorted(w for w in windows if windows[w]["provenance_tag"] == "fresh_reserved"),
        excluded=e["episode_groups"],
        source_window_ids=groups,
        episode_ids={part: [k for k, ep in specs.items() if ep["split"] == part] for part in PARTS},
    )
    contract["sha256"] = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return contract, specs, windows


def checked():
    contract, specs, windows = freeze()
    if yaml.safe_load(SPLITS.read_text()) != contract:
        raise ValueError("split mismatch")
    return contract, specs, windows


def metadata(windows, ids):
    """Alternative designs use only recorded metadata, never held-out outcomes."""
    for design in DESIGNS:
        groups = partition(ids, design)
        train = [windows[w] for w in groups["train"]]
        regimes = {w["regime_group"] for w in train}
        for part, group in groups.items():
            rows = [windows[w] for w in group]
            counts = Counter(w["chiller_pattern"].index("1") + 1 for w in rows)
            action = [
                [w["recorded_setpoint_counts"][a] for w in rows] for a in ("285.95", "286.15")
            ]
            print(
                design,
                part,
                len(rows),
                int(rows[0]["start_time_s"]),
                int(rows[-1]["end_time_s"]),
                [counts[i] for i in range(1, 7)],
                dict(Counter(w["regime_group"][:2] for w in rows)),
                [(sum(x), sum(i > 0 for i in x)) for x in action],
                "unseen regime windows",
                sum(w["regime_group"] not in regimes for w in rows),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    if parser.parse_args().write:
        SPLITS.write_text(yaml.safe_dump(freeze()[0], sort_keys=False))
    contract, _, windows = checked()
    print(contract["sha256"])
    metadata(windows, sum(contract["source_window_ids"].values(), []))
