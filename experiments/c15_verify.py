"""Independent verification of C15 matched 9-policy synthetic comparator outputs.

Recomputes B5 selection, B6 outer-envelope equivalence against Proposed, B7 pooled
subset screening, B1-B4 screens, C13 two-stage persistence, matched policy inputs,
file digests, and optional two-run determinism without invoking recovery.strong or
recovery.baselines decision helpers.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from typing import Any

from experiments.c14_verify import CENTERS, MENU, reference as c14_reference, require
from models.hypotheses import HYPOTHESES
from models.features import TARGETS

C14_POLICIES = ("B1", "B2", "B3", "B4")
C15_POLICIES = ("B5", "B6", "B7", "Proposed")


def _select_b5(row: dict[str, Any]) -> str | None:
    retained = row["retained_hypotheses"]
    if not retained:
        return None
    avail_rank = {"VALID": 0, "DIAGNOSTIC_ONLY": 1, "PENDING_STARTUP": 2}
    h_idx = {h: i for i, h in enumerate(HYPOTHESES)}

    def key(h: str) -> tuple[int, float, int, int]:
        av = avail_rank.get(row["availability_by_h"][h], 3)
        z = row["residual_z_by_h"][h]
        zc = float(z) if (z is not None and isfinite(float(z)) and float(z) >= 0.0) else float("inf")
        zb = round(zc / 1e-12) * 1e-12 if isfinite(zc) else zc
        return (av, zb, 0 if h == "H0_full" else 1, h_idx[h])

    return min(retained, key=key)


def _reference_c15(row: dict[str, Any], grouped_q: dict[str, float], pooled_widths: list[float], scales: list[float]) -> tuple[str, list[float], float | None, str | None]:
    policy = row["policy"]
    retained = row["retained_hypotheses"]
    if not retained:
        return "NO_RETAINED_HYPOTHESIS", [], None, None
    quality = row["quality"]
    sup_by_h = row["supported_by_h"]
    preds = row["predictions"]

    if policy == "B5":
        h_star = _select_b5(row)
        assert h_star is not None
        sup = sup_by_h[h_star]
        if not any(sup):
            return "UNSUPPORTED", [], None, h_star
        q_val = grouped_q.get(f"{h_star}|{quality[h_star]}|supported")
        if q_val is None:
            return "CALIBRATION_BLOCKED", [], None, h_star
        widths = [q_val * s for s in scales]
        losses = {}
        for a, ok in zip(MENU, sup, strict=True):
            if not ok:
                continue
            pred = preds[str(a)][h_star]
            losses[a] = max(abs(y - c) + w for y, c, w in zip(pred, CENTERS, widths, strict=True))
        feasible = [a for a in MENU if a in losses and losses[a] <= 2.0]
        if not feasible:
            return "LIMIT", [], None, h_star
        pick = max(feasible)
        av = row["availability_by_h"][h_star]
        alarm = row["alarm_by_h"][h_star]
        cons = len(feasible) == 1 or av != "VALID" or alarm
        return ("CONSERVATIVE" if cons else "ACCEPT"), feasible, pick, h_star

    # Unanimous multi-hypothesis comparators: B6 (grouped outer envelope), Proposed (grouped), B7 (pooled)
    outer_losses = {}
    for idx, a in enumerate(MENU):
        per_h_losses = []
        for h in retained:
            if not sup_by_h[h][idx]:
                return "UNSUPPORTED", [], None, None
            if policy == "B7":
                widths = pooled_widths
            else:
                q_val = grouped_q.get(f"{h}|{quality[h]}|supported")
                if q_val is None:
                    return "CALIBRATION_BLOCKED", [], None, None
                widths = [q_val * s for s in scales]
            pred = preds[str(a)][h]
            per_h_losses.append(max(abs(y - c) + w for y, c, w in zip(pred, CENTERS, widths, strict=True)))
        outer_losses[a] = max(per_h_losses)

    if row["abstention_signal"]:
        return "ABSTAIN", [], None, None
    feasible = [a for a in MENU if outer_losses[a] <= 2.0]
    if not feasible:
        return "LIMIT", [], None, None
    pick = max(feasible)
    return ("CONSERVATIVE" if len(feasible) == 1 else "ACCEPT"), feasible, pick, None


def _check_persistence(rows: list[dict[str, Any]], *, is_b5_aware: bool = False) -> None:
    require(len(rows) == 285, "Truncated episode trace")
    last_failure = -100
    last_partial = -100
    for i, row in enumerate(rows):
        require(row["step"] == i + 3 and row["target_s"] - row["origin_s"] == 300, "Clock/horizon error")
        require(row["override_k"] is None and row["control_authorized"] is False, "Unauthorized control")
        reason = row["proposed"]["reason"]
        pick = row["proposed"]["candidate_k"]
        if is_b5_aware:
            cons = bool(row["proposed"]["conservative"])
        else:
            cons = len(row["proposed"]["feasible"]) == 1 or reason == "WARNING"
        if pick is None:
            last_failure = i
        elif cons:
            last_partial = i
        if i - last_failure < 4:
            mode = "ESCALATED"
        elif i - last_failure < 6 or i - last_partial < 2:
            mode = "CONSERVATIVE"
        else:
            mode = "NORMAL"
        backup = mode == "ESCALATED"
        require(row["delay_remaining"] == max(0, last_failure + 2 - i), "Delay mismatch")
        require(
            row["mode"] == mode
            and row["backup"] == backup
            and row["alert"] == (pick is None)
            and row["shadow_candidate_k"] == (None if backup else pick),
            f"Persistence mismatch at {row['policy']}/{row['episode']}/{row['step']}",
        )


def _verify_slice(
    trace_path: Path,
    slice_summary: dict[str, Any],
    grouped_q: dict[str, float],
    pooled_widths: list[float],
    scales: list[float],
    expected_episodes: int,
) -> dict[str, Any]:
    raw = trace_path.read_bytes()
    episodes: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        episodes[(row["episode"], row["policy"])].append(row)

    ep_names = {ep for ep, _ in episodes}
    require(len(ep_names) == expected_episodes, f"Expected {expected_episodes} episodes in {trace_path.name}")
    active_policies = C14_POLICIES + C15_POLICIES
    require(
        set(episodes) == {(ep, p) for ep in ep_names for p in active_policies},
        f"Incomplete policy coverage in {trace_path.name}",
    )

    for ep in sorted(ep_names):
        # Verify exact B6 vs Proposed equality per origin
        for r6, rp in zip(episodes[(ep, "B6")], episodes[(ep, "Proposed")], strict=True):
            for col in ("mode", "alert", "backup", "shadow_candidate_k", "delay_remaining", "streak"):
                require(r6[col] == rp[col], f"B6 vs Proposed {col} mismatch at {ep}/{r6['step']}")
            require(
                r6["proposed"]["candidate_k"] == rp["proposed"]["candidate_k"]
                and r6["proposed"]["feasible"] == rp["proposed"]["feasible"],
                f"B6 vs Proposed screen mismatch at {ep}/{r6['step']}",
            )

        # Verify matched base inputs across B1-B4 and B5-Proposed
        for p in C14_POLICIES:
            rows = episodes[(ep, p)]
            for r, r_ref in zip(rows, episodes[(ep, "B1")], strict=True):
                for f in ("predictions", "residual_z", "previous_k", "valid", "recorded_k", "supported"):
                    require(r[f] == r_ref[f], f"Unmatched C14 input {f} at {ep}/{p}")
            for r in rows:
                reason, feas, pick = c14_reference(r, pooled_widths)
                require(
                    (r["proposed"]["reason"], r["proposed"]["feasible"], r["proposed"]["candidate_k"])
                    == (reason, feas, pick),
                    f"C14 reference mismatch at {ep}/{p}/{r['step']}",
                )
            _check_persistence(rows, is_b5_aware=False)

        for p in C15_POLICIES:
            rows = episodes[(ep, p)]
            for r, r_ref in zip(rows, episodes[(ep, "Proposed")], strict=True):
                for f in ("predictions", "retained_hypotheses", "quality", "previous_k", "recorded_k", "supported_by_h"):
                    require(r[f] == r_ref[f], f"Unmatched C15 input {f} at {ep}/{p}")
            for r in rows:
                reason, feas, pick, h_star = _reference_c15(r, grouped_q, pooled_widths, scales)
                require(
                    r["proposed"]["feasible"] == feas and r["proposed"]["candidate_k"] == pick,
                    f"C15 screen mismatch at {ep}/{p}/{r['step']}: got {(r['proposed']['feasible'], r['proposed']['candidate_k'])} vs {(feas, pick)}",
                )
                if p == "B5":
                    require(r["proposed"]["selected_hypothesis"] == h_star, f"B5 hypothesis mismatch at {ep}/{r['step']}")
            _check_persistence(rows, is_b5_aware=(p == "B5"))

    # Reconstruct summary aggregates
    for p in active_policies:
        p_rows = [row for ep in ep_names for row in episodes[(ep, p)]]
        sel = Counter(r["shadow_candidate_k"] for r in p_rows if not r["backup"])
        got = dict(
            origins=len(p_rows),
            modes=Counter(r["mode"] for r in p_rows),
            screens=Counter(r["proposed"]["reason"] for r in p_rows),
            alerts=sum(1 for r in p_rows if r["alert"]),
            backup=sum(1 for r in p_rows if r["backup"]),
            low=sel[MENU[0]],
            high=sel[MENU[1]],
        )
        expected_p = {k: v for k, v in slice_summary["policies"][p].items() if k != "selected_hypotheses"}
        require(got == expected_p, f"Policy summary mismatch for {p} in {trace_path.name}")
    return {"episodes": len(ep_names), "decisions": sum(len(v) for v in episodes.values())}


def verify(run_dir: Path, c12_dir: Path, *, compare_dir: Path | None = None) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    require(summary_path.is_file(), f"Missing {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    require(summary["checkpoint"] == "C15" and summary["evidence_tier"] == "SYNTHETIC_ONLY", "Bad tier/checkpoint")
    require(summary["control_authorized"] is False and summary["gate_a"] == "BLOCKED", "Governance violation")
    require(sha256((run_dir / "trace_tune.jsonl").read_bytes()).hexdigest() == summary["trace_tune_sha256"], "Tune trace digest mismatch")
    require(sha256((run_dir / "trace_fixtures.jsonl").read_bytes()).hexdigest() == summary["trace_fixtures_sha256"], "Fixture trace digest mismatch")
    require(sha256((run_dir / "policy_comparison.csv").read_bytes()).hexdigest() == summary["policy_comparison_sha256"], "CSV digest mismatch")
    require(summary["config"] == sha256(Path("configs/c15.yaml").read_bytes()).hexdigest(), "Config hash mismatch")

    freeze = json.loads((c12_dir / "model_freeze_manifest.json").read_text(encoding="utf-8"))
    require(summary["freeze"] == freeze["freeze_manifest_sha256"], "Freeze mismatch")
    bank_meta = freeze["c10_calibration_contract"]["synthetic_contract_bank"]
    scales = [bank_meta["scales_k"][t] for t in TARGETS]
    grouped_q = bank_meta["grouped_quantiles"]
    pooled_widths = [s * bank_meta["pooled_quantile"] for s in scales]
    require(
        all(isfinite(w) and isclose(w, v) for w, v in zip(pooled_widths, summary["half_widths_k"], strict=True)),
        "Pooled half-width mismatch",
    )

    tune_res = _verify_slice(
        run_dir / "trace_tune.jsonl", summary["clean_tune"], grouped_q, pooled_widths, scales, 16
    )
    fx_res = _verify_slice(
        run_dir / "trace_fixtures.jsonl", summary["c06_fixtures"], grouped_q, pooled_widths, scales, 10
    )

    mismatches: list[str] = []
    if compare_dir is not None:
        require(run_dir.resolve() != compare_dir.resolve(), "Distinct run directories required")
        verify(compare_dir, c12_dir, compare_dir=None)
        for fname in ("summary.json", "trace_tune.jsonl", "trace_fixtures.jsonl", "policy_comparison.csv"):
            if sha256((run_dir / fname).read_bytes()).hexdigest() != sha256((compare_dir / fname).read_bytes()).hexdigest():
                mismatches.append(fname)
        require(not mismatches, f"Replay determinism mismatch: {mismatches}")

    return {
        "checkpoint": "C15",
        "evidence_tier": "SYNTHETIC_ONLY",
        "clean_tune_decisions_verified": tune_res["decisions"],
        "fixture_decisions_verified": fx_res["decisions"],
        "total_decisions_verified": tune_res["decisions"] + fx_res["decisions"],
        "b6_vs_proposed_mismatches": (
            summary["clean_tune"]["b6_vs_proposed_equivalence"]["outcome_mismatches"]
            + summary["c06_fixtures"]["b6_vs_proposed_equivalence"]["outcome_mismatches"]
        ),
        "mismatches": mismatches,
        "reproducible": compare_dir is not None and not mismatches,
        "control_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--c12", type=Path, required=True)
    parser.add_argument("--compare", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.c12, compare_dir=args.compare), indent=2))


if __name__ == "__main__":
    main()
