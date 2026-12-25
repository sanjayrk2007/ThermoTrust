"""Synthetic C11 fixtures and deterministic replay. No observation data."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import time

from experiments.c10_calibrate import preflight
from models import calibration as c10
from models.features import TARGETS, SUBSETS
from models.hypotheses import HypothesisEvidence, HypothesisManager, HYPOTHESES
from recovery.gate import ACTIONS, LOW, HIGH, Cost, TIER, load_cost, optimize

N = 1000
BASE = (300.0, 295.0, 286.0)
LIMITS = {t: (v - 2, v + 2) for t, v in zip(TARGETS, BASE)}
GOV = dict(
    gate_a="BLOCKED",
    gate_b="PENDING",
    controller_readiness="BLOCKED",
    empirical_calibration="BLOCKED",
    upstream_permission="UNCONFIRMED",
    final_evaluation="PENDING",
    blk_017="OPEN",
    control_authorized=False,
)
FILES = (
    "configs/cost.yaml",
    "configs/plant.yaml",
    "models/calibration.py",
    "models/predictor.py",
    "models/features.py",
    "models/hypotheses.py",
    "experiments/c10_calibrate.py",
    "handoffs/C10.yaml",
    "handoffs/C10A.yaml",
    "data/splits.yaml",
    "recovery/gate.py",
    "recovery/agreement.py",
    "experiments/c11_optimize.py",
    "experiments/c11_verify.py",
)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def fixture_bank(sparse=False):
    """Exact unit half-width, or nine clean sources with unverified independence."""
    n = 9 if sparse else 40
    windows = [f"artificial-{i}" for i in range(n)]
    rows = [
        c10.Observation(
            w,
            w + quality,
            0,
            300,
            c10.Group(h, quality, "supported"),
            BASE,
            (301.0, 295.0, 286.0),
            LOW,
            LOW,
        )
        for w in windows
        for h in HYPOTHESES
        for quality in (("clean",) if sparse else ("clean", "degraded"))
    ]
    return c10.fit(rows, (1.0, 1.0, 1.0), allowed_windows=windows, independent=not sparse)


def case(label, masks, *, previous=None, weights=None):
    names = HYPOTHESES[: len(masks)]
    predictions = {}
    for i, a in enumerate(ACTIONS):
        predictions[a] = {
            h: (BASE[0] + (i * 0.5 if mask & (1 << i) else 2.0), *BASE[1:])
            for h, mask in zip(names, masks)
        }
    return dict(
        id=label,
        names=names,
        predictions=predictions,
        support={h: [True, True] for h in names},
        quality={h: "clean" for h in names},
        previous=previous,
        weights=asdict(weights or load_cost()),
        sparse=False,
    )


def fixtures(seed):
    cost = load_cost()
    for label, masks in (
        ("full", [3, 3]),
        ("partial", [1, 3]),
        ("disjoint", [1, 2]),
        ("empty_union", [0, 0]),
        ("high_only", [2, 2]),
        ("eight", [3] * 8),
        ("none", []),
    ):
        yield case(label, masks, weights=cost)
    yield case("tie_order", [3], weights=Cost(0.0, 0.0))
    yield case("tie_previous", [3], previous=LOW, weights=Cost(1.0, 1.0))
    yield case("switch", [3], previous=LOW, weights=Cost(1.0, 2.0))
    h = HYPOTHESES[0]
    for label in (
        "missing_interval",
        "missing_support",
        "upstream",
        "boundary",
        "multi_target",
        "sparse",
    ):
        c = case(label, [3, 3], weights=cost)
        if label == "missing_interval":
            c["predictions"][HIGH].pop(h)
        if label == "missing_support":
            c["support"][h][1] = False
        if label == "upstream":
            c["support"][h] = [False, False]
        if label == "boundary":
            c["predictions"][LOW][h] = (299.0, 296.0, 285.0)
        if label == "multi_target":
            c["predictions"][HIGH][h] = (298.0, 297.0, 284.0)
        if label == "sparse":
            c["sparse"] = True
        yield c
    rng = Random(seed)
    for i in range(N):
        n = rng.randint(1, 8)
        c = case(
            f"random_{i:04}",
            [3] * n,
            previous=rng.choice([None, *ACTIONS]),
            weights=Cost(rng.choice([0.0, 0.25, 1.0]), rng.choice([0.0, 0.25, 1.0, 2.0])),
        )
        for h in c["names"]:
            c["quality"][h] = rng.choice(("clean", "degraded"))
            for j, a in enumerate(ACTIONS):
                c["support"][h][j] = rng.random() > 0.05
                if rng.random() < 0.025:
                    c["predictions"][a].pop(h)
                else:
                    c["predictions"][a][h] = tuple(
                        (
                            v + rng.choice((-2.0, 2.0))
                            if rng.random() < 0.09
                            else v + rng.choice((0.0, -1.0, 1.0, 0.5))
                        )
                        for v in BASE
                    )
        yield c


def manager(c):
    ev = {
        h: HypothesisEvidence(
            h, SUBSETS[h], "VALID", h in c["names"], h not in c["names"], False, 0
        )
        for h in HYPOTHESES
    }
    sup = {
        h: dict(zip(("low_supported", "high_supported"), c["support"].get(h, [False, False])))
        for h in HYPOTHESES
    }
    return HypothesisManager().evaluate_origin(
        episode_id=c["id"],
        source_window_id="synthetic",
        origin_s=0,
        target_s=300,
        logged_action_k=None,
        evidence_by_h=ev,
        candidate_support_by_h=sup,
    )


def solve(c, bank):
    return optimize(
        bank,
        manager(c),
        c["predictions"],
        c["quality"],
        LIMITS,
        previous_action_k=c["previous"],
        cost=Cost(**c["weights"]),
        synthetic=True,
    ).to_dict()


def plot(folder, name, title, labels, values, columns, maximum):
    """Small labeled SVG matrix with a common scale per panel."""
    from html import escape

    width = 300 + len(columns) * 145
    height = 130 + len(labels) * 32
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#f6f9fc"/>',
        '<g font-family="Arial,sans-serif" fill="#12304b" font-size="13">',
        '<text x="18" y="23" fill="#a54a18" font-weight="bold">C11  /  SYNTHETIC ONLY</text>',
        f'<text x="18" y="53" font-size="19" font-weight="bold">{escape(title)}</text>',
    ]
    for j, col in enumerate(columns):
        svg.append(f'<text x="{346+j*145}" y="86" text-anchor="middle">{escape(col)}</text>')
    for i, (label, row) in enumerate(zip(labels, values)):
        y = 96 + i * 32
        svg.append(f'<text x="18" y="{y+19}">{escape(label)}</text>')
        for j, v in enumerate(row):
            x = 280 + j * 145
            shade = v / maximum if maximum else 0
            ink = "white" if shade > 0.58 else "#10273d"
            svg.extend(
                [
                    f'<rect x="{x}" y="{y}" width="132" height="29" rx="3" fill="#006563" opacity="{.08+.92*shade:.4f}"/>',
                    f'<text x="{x+66}" y="{y+19}" text-anchor="middle" fill="{ink}">{v:g}</text>',
                ]
            )
    (folder / (name + ".svg")).write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")


def figures(folder, rows, reasons):
    folder.mkdir()
    named = {k: v for k, v in rows.items() if not k.startswith("random_")}
    example = named["partial"]["feasible_actions_by_hypothesis"]
    cols = [f"{a} K" for a in ACTIONS]
    plot(
        folder,
        "admissibility",
        "Partial agreement · admissible = 1",
        example,
        [[int(a in actions) for a in ACTIONS] for actions in example.values()],
        cols,
        1,
    )
    plot(
        folder,
        "common",
        "Common actions · admissible = 1",
        named,
        [[int(a in d["common_admissible_actions"]) for a in ACTIONS] for d in named.values()],
        cols,
        1,
    )
    plot(
        folder,
        "agreement",
        "Agreement and completeness",
        named,
        [
            [d["agreement_index"], int(d["evidence_complete"]), int(d["empty_union"])]
            for d in named.values()
        ],
        ["D", "Complete", "Empty union"],
        1,
    )
    costs = {
        k: [d["candidate_costs"][a] for a in ACTIONS]
        for k, d in named.items()
        if d["candidate_costs"]
    }
    plot(
        folder,
        "costs",
        "Prospective cost · proxy units",
        costs,
        costs.values(),
        cols,
        max(map(max, costs.values())) or 1,
    )
    plot(
        folder,
        "abstentions",
        "Abstention codes · overlapping counts",
        sorted(reasons),
        [[reasons[k]] for k in sorted(reasons)],
        ["Cases"],
        max(reasons.values()),
    )
    counts = Counter(
        len(r["retained_hypotheses"]) for k, r in rows.items() if k.startswith("random_")
    )
    failures = Counter(
        len(r["retained_hypotheses"])
        for k, r in rows.items()
        if k.startswith("random_") and not r["envelope_equivalence_verified"]
    )
    plot(
        folder,
        "equivalence",
        "Randomized checks by retained count",
        [f"{i} retained" for i in sorted(counts)],
        [[counts[i] - failures[i], failures[i]] for i in sorted(counts)],
        ["Matched", "Mismatched"],
        max(counts.values()),
    )


def save(out, seed, rows, pre):
    def dump(name, data):
        (out / (name + ".json")).write_text(
            json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )

    reasons = Counter(code for d in rows.values() for code in d["abstention_reason_codes"])
    tested = [d for d in rows.values() if d["retained_hypotheses"]]
    if not all(d["envelope_equivalence_verified"] for d in tested):
        raise ValueError("Envelope check failed")
    dump("decisions", rows)
    with (out / "decisions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "case_id",
                "evidence_tier",
                "status",
                "selected_k",
                "D",
                "empty_union",
                "complete",
                "tie_break",
                "reasons",
            ]
        )
        for k, d in rows.items():
            writer.writerow(
                [
                    k,
                    TIER,
                    d["decision_status"],
                    d["selected_action_k"],
                    d["agreement_index"],
                    d["empty_union"],
                    d["evidence_complete"],
                    d["tie_break"],
                    "|".join(d["abstention_reason_codes"]),
                ]
            )
    dump(
        "agreement_summary",
        dict(
            cases=len(rows),
            empty_union=sum(d["empty_union"] for d in rows.values()),
            complete=sum(d["evidence_complete"] for d in rows.values()),
            status=Counter(d["decision_status"] for d in rows.values()),
            distribution=Counter(str(d["agreement_index"]) for d in rows.values()),
        ),
    )
    dump(
        "cost_summary",
        dict(
            proxy_units=True,
            ties=Counter(d["tie_break"] for d in tested),
            recommendations=Counter(
                str(d["selected_action_k"]) for d in tested if d["selected_action_k"] is not None
            ),
        ),
    )
    dump("abstention_reasons", reasons)
    dump(
        "equivalence_report",
        dict(
            randomized=N,
            compared=len(tested),
            mismatches=sum(not d["envelope_equivalence_verified"] for d in tested),
            unsupported_or_unavailable=sum(
                d["selected_action_k"] is not None
                and not d["c10_authorized"][d["selected_action_k"]]
                for d in tested
            ),
            authorized_commands=sum(d["control_authorized"] for d in rows.values()),
        ),
    )
    figures(out / "figures", rows, reasons)
    dump(
        "decision_manifest",
        dict(
            checkpoint="C11",
            seed=seed,
            evidence_tier=TIER,
            governance=GOV,
            cases=len(rows),
            actions_k=ACTIONS,
            targets=TARGETS,
            hypotheses=HYPOTHESES,
            horizon_s=c10.HORIZON_S,
            synthetic_limits_k=LIMITS,
            preflight=pre,
            source_hashes={p: digest(p) for p in FILES},
            outputs={
                p.relative_to(out).as_posix(): digest(p)
                for p in sorted(out.rglob("*"))
                if p.is_file()
            },
        ),
    )


def run(out, seed):
    start = time.perf_counter()
    if type(seed) != int:
        raise ValueError("integer seed required")
    out.mkdir(parents=True, exist_ok=False)
    pre = preflight()
    if pre["policy"] != "ABSTAIN" or pre["production_intervals"] is not False:
        raise ValueError("Review changed C10 status")
    banks = {flag: fixture_bank(flag) for flag in (False, True)}
    rows = {c["id"]: solve(c, banks[c["sparse"]]) for c in fixtures(seed)}
    save(out, seed, rows, pre)
    (out / "runtime.json").write_text(json.dumps({"elapsed_s": time.perf_counter() - start}) + "\n")
    print(out, len(rows), TIER)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic", required=True, action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    run(args.out, args.seed)
