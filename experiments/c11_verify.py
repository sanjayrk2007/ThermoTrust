"""Independent fixture oracle. Does not call the optimizer or C10 interval methods."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments.c11_optimize import fixtures, save, digest, preflight, TIER, LIMITS, N
from models.hypotheses import HYPOTHESES
from models.features import TARGETS
from models.predictor import CANDIDATE_ACTIONS_K as ACTIONS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def oracle(c):
    """Artificial calibration errors are exactly one K for every supported group."""
    names = c["names"]
    support = {h: [a for i, a in enumerate(ACTIONS) if c["support"][h][i]] for h in names}
    statuses = {
        h: (
            "INCOMPATIBLE"
            if h not in names
            else "PLAUSIBLE_SUPPORTED" if support[h] else "PLAUSIBLE_UNSUPPORTED"
        )
        for h in HYPOTHESES
    }
    accepted = {h: [] for h in names}
    reasons = {}
    available = {}
    violations = {}
    envelope = {}
    eligible = {}
    screened = []
    costs = {}
    breakdown = {}
    prev = c["previous"]
    upstream = not any(all(a in support[h] for h in names) for a in ACTIONS)
    for i, a in enumerate(ACTIONS if names else ()):
        effort = float(c["weights"]["effort_weight"]) if i == 0 else 0.0
        switch = 0.0 if prev in (None, a) else float(c["weights"]["switch_weight"])
        costs[a] = effort + switch
        breakdown[a] = dict(effort=effort, switch=switch, total=costs[a])
        available[a] = {}
        violations[a] = {}
        flags = set()
        centers = []
        for h in names:
            available[a][h] = False
            if a not in support[h]:
                flags.add("UNSUPPORTED_ACTION")
            elif h not in c["predictions"][a]:
                flags.add("MISSING_PREDICTION")
            elif c["sparse"]:
                flags.update(["MISSING_INTERVAL", "UNCALIBRATED_GROUP", "CALIBRATION_BLOCKED"])
            else:
                available[a][h] = True
                center = c["predictions"][a][h]
                centers.append(center)
                # Equivalent eroded box on centers, independent of the production code.
                failed = [
                    t
                    for t, x in zip(TARGETS, center)
                    if not LIMITS[t][0] + 1 <= x <= LIMITS[t][1] - 1
                ]
                if failed:
                    violations[a][h] = failed
                    flags.add("CONSTRAINT_VIOLATION")
                else:
                    accepted[h].append(a)
        reasons[a] = sorted(flags)
        eligible[a] = len(centers) == len(names) and not upstream
        if eligible[a]:
            extrema = [(min(col) - 1, max(col) + 1) for col in zip(*centers)]
            envelope[a] = list(zip(*extrema))
            if all(LIMITS[t][0] <= l <= u <= LIMITS[t][1] for t, (l, u) in zip(TARGETS, extrema)):
                screened.append(a)
    union = [a for a in ACTIONS if any(a in s for s in accepted.values())]
    common = [a for a in union if all(a in s for s in accepted.values())]
    require(common == screened, "independent envelope mismatch")
    status = "ABSTAIN"
    tie = "NONE"
    selected = None
    codes = set()
    if not names:
        codes.add("NO_RETAINED_HYPOTHESIS")
    elif not common:
        codes.update(["EMPTY_COMMON_SET"])
        if upstream:
            codes.add("UPSTREAM_ABSTENTION")
        for flags in reasons.values():
            codes.update(flags)
    else:
        status = "RECOMMEND"
        selected = min(common, key=lambda a: (costs[a], a != prev, ACTIONS.index(a)))
        tie = "UNIQUE"
        if len(common) == 2 and len(set(costs.values())) == 1:
            tie = "PREVIOUS" if prev in common else "ORDER"
    return dict(
        decision_status=status,
        selected_action_k=selected,
        candidate_actions_k=ACTIONS,
        retained_hypotheses=names,
        plausibility=statuses,
        feasible_actions_by_hypothesis=accepted,
        supported_actions_by_hypothesis=support,
        common_admissible_actions=common,
        union_admissible_actions=union,
        agreement_index=len(common) / len(union) if union else 0.0,
        empty_union=not union,
        empty_hypotheses=not names,
        evidence_complete=bool(names) and all(eligible.values()),
        candidate_costs=costs,
        cost_breakdown=breakdown,
        outer_envelopes=envelope,
        envelope_equivalence_verified=bool(names),
        interval_availability=available,
        constraint_violations=violations,
        candidate_reasons=reasons,
        c10_authorized=eligible,
        abstention_reason_codes=sorted(codes),
        tie_break=tie,
        evidence_tier=TIER,
        control_authorized=False,
    )


def hashes(folder):
    return {
        p.relative_to(folder).as_posix(): digest(p)
        for p in folder.rglob("*")
        if p.is_file() and p != folder / "runtime.json"
    }


def verify(run, compare):
    require(run.resolve() != compare.resolve(), "distinct replays required")
    seed = json.loads((run / "decision_manifest.json").read_text())["seed"]
    require(type(seed) == int, "invalid seed")
    rows = {c["id"]: oracle(c) for c in fixtures(seed)}
    require(len(rows) == N + 16, "fixture inventory")
    for k, d in zip(("full", "partial", "disjoint", "empty_union", "high_only"), (1, 0.5, 0, 0, 1)):
        require(rows[k]["agreement_index"] == d, k)
    with TemporaryDirectory() as tmp:
        # Reuse formatting only. Every decision field comes from the oracle.
        save(Path(tmp), seed, rows, preflight())
        expected = hashes(Path(tmp))
    for folder in (run, compare):
        with (folder / "decisions.csv").open(newline="", encoding="utf-8") as stream:
            ids = [r["case_id"] for r in csv.DictReader(stream)]
        require(len(ids) == len(set(ids)) and set(ids) == set(rows), "duplicate or missing case")
        runtime = json.loads((folder / "runtime.json").read_text())
        require(
            set(runtime) == {"elapsed_s"}
            and type(runtime["elapsed_s"]) in (int, float)
            and math.isfinite(runtime["elapsed_s"])
            and runtime["elapsed_s"] >= 0,
            "invalid runtime",
        )
        actual = hashes(folder)
        changed = [
            k for k in sorted(expected.keys() | actual.keys()) if actual.get(k) != expected.get(k)
        ]
        require(not changed, f"artifact mismatch: {changed}")
    require(hashes(run) == hashes(compare), "replays differ")
    return dict(
        cases=len(rows),
        randomized=N,
        verified_files=len(expected),
        mismatches=[],
        unsupported_selections=0,
        missing_interval_selections=0,
        unauthorized_commands=0,
        evidence_tier=TIER,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--compare", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(verify(args.run, args.compare), indent=2))
