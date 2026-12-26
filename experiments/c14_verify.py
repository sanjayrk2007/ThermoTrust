"""Reconstruct fixed C14 screens and persistence independently from saved evidence."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

from experiments.c05_split import checked

MENU = (285.95, 286.15)
CENTERS = (300., 295., 286.)


def require(cond, message):
    if not cond:
        raise ValueError(message)


def reference(row, widths):
    """Compute worst absolute excursion from the center of the three 4 K boxes."""
    p, z, prev = row["policy"], row["residual_z"], row["previous_k"]
    supported = row["supported"]
    if not row["valid"]:
        return "INVALID_EVIDENCE", [], None
    if not any(supported):
        return "UNSUPPORTED", [], None
    if p in ("B1", "B3"):
        if z is None:
            return "MISSING_RESIDUAL", [], None
        if z >= (4 if p == "B1" else 8):
            return "RESIDUAL_ALARM", [], None
    losses = {}
    for a, ok, prediction in zip(MENU, supported, row["predictions"], strict=True):
        if ok:
            losses[a] = max(abs(y-c) + (w if p == "B4" else 0.)
                            for y, c, w in zip(prediction, CENTERS, widths, strict=True))
    choices = [a for a, loss in losses.items() if loss <= 2.]
    if not choices:
        return "LIMIT", [], None
    # At 1 effort unit versus a 0.25 switch penalty, high wins any cost tie-break.
    if p == "B3" and z >= 4:
        return "WARNING", choices, min(choices, key=lambda a: (losses[a], -a))
    hold = p in ("B1", "B3") and prev in choices
    return "ACCEPT", choices, prev if hold else max(choices)


def check_episode(rows, spec, widths):
    require(len(rows) == 285, "Truncated episode")
    last_failure = last_partial = -100
    for i, row in enumerate(rows):
        origin = spec["start_time_s"] + (i+3)*300
        require(row["step"] == i+3 and row["origin_s"] == origin
                and row["target_s"] == origin + 300, "Clock drift")
        require(row["override_k"] is None and row["control_authorized"] is False,
                "Unauthorized command")
        reason, feasible, pick = reference(row, widths)
        screen = row["proposed"]
        require((screen["reason"], screen["feasible"], screen["candidate_k"]) ==
                (reason, feasible, pick), "Comparator mismatch")
        require(screen["conservative"] == (len(feasible) == 1 or reason == "WARNING"),
                "Conservative flag mismatch")
        require(row["delay_remaining"] in (0, 1, 2), "Invalid delay")
        if pick is None:
            last_failure = i
        elif len(feasible) == 1 or reason == "WARNING":
            last_partial = i
        if i - last_failure < 4:
            mode = "ESCALATED"
        elif i - last_failure < 6 or i - last_partial < 2:
            mode = "CONSERVATIVE"
        else:
            mode = "NORMAL"
        require(row["delay_remaining"] == max(0, last_failure + 2 - i), "Delay mismatch")
        backup = mode == "ESCALATED"
        require(row["mode"] == mode and row["backup"] == backup and row["alert"] == (pick is None)
                and row["shadow_candidate_k"] == (None if backup else pick), "Persistence mismatch")


def verify(folder, c12):
    summary = json.loads((folder / "summary.json").read_text())
    raw = (folder / "trace.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == summary["trace_sha256"], "Trace digest mismatch")
    require(summary["evidence_tier"] == "SYNTHETIC_ONLY" and summary["control_authorized"] is False
            and summary["gate_a"] == "BLOCKED" and summary["episodes"] == 16
            and summary["windows"] == 8, "Scope drift")
    freeze = json.loads((c12 / "model_freeze_manifest.json").read_text())
    require(summary["freeze"] == freeze["freeze_manifest_sha256"], "Freeze mismatch")
    require(summary["config"] == sha256(Path("configs/c14.yaml").read_bytes()).hexdigest(),
            "Config drift")
    require(summary["checkpoint"] == "C14" and summary["history_rows_per_episode"] == 3
            and set(summary["policies"]) == {"B1", "B2", "B3", "B4"}, "Contract drift")
    pool = freeze["c10_calibration_contract"]["synthetic_contract_bank"]
    widths = [pool["scales_k"][t]*pool["pooled_quantile"]
              for t in ("Tcw_returnPipe", "Tcw_supply", "Tchw_supply")]
    require(summary["pooled_count"] == pool["pooled_count"] == 40
            and summary["pooled_quantile"] == pool["pooled_quantile"]
            and all(isfinite(w) and isclose(w, v) for w, v in
                    zip(widths, summary["half_widths_k"], strict=True)), "Pool drift")
    _, specs, _ = checked()
    tune = {k for k, v in specs.items() if v["split"] == "tune"}
    episodes = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        episodes[row["episode"], row["policy"]].append(row)
    policies = ("B1", "B2", "B3", "B4")
    require(set(episodes) == {(k, p) for k in tune for p in policies}, "Membership drift")
    for (k, p), rows in episodes.items():
        check_episode(rows, specs[k], widths)
        for row, ref in zip(rows, episodes[k, "B1"], strict=True):
            require(all(row[f] == ref[f] for f in ("predictions", "residual_z", "previous_k",
                                                    "valid", "recorded_k", "supported")),
                    "Unmatched policy inputs")
    for p in policies:
        rows = [row for k in tune for row in episodes[k, p]]
        selected = Counter(r["shadow_candidate_k"] for r in rows)
        require(summary["policies"][p] == dict(
            origins=len(rows), modes=Counter(r["mode"] for r in rows),
            screens=Counter(r["proposed"]["reason"] for r in rows),
            alerts=sum(r["alert"] for r in rows), backup=selected[None],
            low=selected[MENU[0]], high=selected[MENU[1]]), "Summary mismatch")
    return sum(map(len, episodes.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--c12", required=True, type=Path)
    args = parser.parse_args()
    print("Verified synthetic policy decisions:", verify(args.run, args.c12))
