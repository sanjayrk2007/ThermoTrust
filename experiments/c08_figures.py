"""Deterministic SVG panels from C08 outputs, never from reference scores."""

import json
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.colors import TwoSlopeNorm
from models.features import SUBSETS, TARGETS


def render(out):
    folder = out / "figures"
    folder.mkdir(exist_ok=True)

    def read(name):
        return json.loads((out / (name + ".json")).read_text())

    m = read("metrics")
    q = read("robustness_report")
    s = read("support_report")
    d = read("prediction_disagreement")
    windows = pd.read_csv(out / "per_window_metrics.csv")
    tier = read("model_bank_manifest")["predecessor_check"]
    tag = (
        "SYNTHETIC • SOFTWARE CHECK ONLY"
        if tier == "SYNTHETIC_ONLY"
        else "EXPLORATORY • DEVELOPMENT ONLY"
    )
    names = list(SUBSETS)

    def panel(file, title, values, rows, cols, delta=False, fmt=".3f"):
        arr = np.array(values, float)
        bound = max(1e-9, np.nanmax(abs(arr)))
        norm = TwoSlopeNorm(0, -bound, bound) if delta else mpl.colors.Normalize(0, bound)
        with mpl.rc_context({"svg.hashsalt": "C08", "svg.fonttype": "none", "font.size": 10}):
            fig = Figure(
                figsize=(max(8, len(cols) * 1.55 + 3), max(3, len(rows) * 0.46 + 2)),
                layout="constrained",
            )
            ax = fig.subplots()
            im = ax.imshow(arr, cmap="RdBu_r" if delta else "viridis", norm=norm, aspect="auto")
            ax.set_xticks(
                range(len(cols)),
                cols,
                rotation=25 if len(cols) > 4 else 0,
                ha="right" if len(cols) > 4 else "center",
            )
            ax.set_yticks(range(len(rows)), rows)
            ax.set_title(title + "\n" + tag, loc="left", fontsize=12, pad=14)
            for (i, j), v in np.ndenumerate(arr):
                rgb = im.cmap(norm(v))[:3]
                color = (
                    "black"
                    if np.dot(rgb, [0.299, 0.587, 0.114]) > 0.53 or not np.isfinite(v)
                    else "white"
                )
                ax.text(
                    j,
                    i,
                    format(v, fmt) if np.isfinite(v) else "N/A",
                    ha="center",
                    va="center",
                    color=color,
                )
            fig.savefig(folder / (file + ".svg"), metadata={"Date": None}, bbox_inches="tight")

    panel(
        "mae", "Tuning MAE (K)", [[m[h][t]["mae"] for t in TARGETS] for h in names], names, TARGETS
    )
    panel(
        "relative",
        "Matched MAE change vs full (%) • positive is worse",
        [
            [
                100 * c["delta_mae"] / c["reference"]["mae"] if c["reference"]["mae"] else None
                for c in [m[h][t]["comparisons"]["H0"] for t in TARGETS]
            ]
            for h in names
        ],
        names,
        TARGETS,
        True,
        "+.2f",
    )
    t = TARGETS[0]
    w = (
        windows[windows.target == t]
        .pivot(index="hypothesis", columns="source_window_id", values="mae")
        .loc[names]
    )
    panel("windows", t + " • MAE by tuning window (K)", w, names, w.columns)
    labels = [r["id"] for r in q]
    panel(
        "corruption",
        t + " • full model MAE (K)",
        [[r["models"]["H0_full"][t][k]["mae"] for k in ("clean", "degraded")] for r in q],
        labels,
        ["Clean", "Fixture"],
    )
    affected = [r for r in q if r["oracle"]]

    def oracle(r):
        values = r["models"]
        unrelated = [values[h][t]["degraded"]["mae"] for h in names[1:] if h != r["oracle"]]
        return [
            values[r["oracle"]][t]["degraded"]["mae"],
            np.mean(unrelated),
            values[names[0]][t]["degraded"]["mae"],
        ]

    panel(
        "oracle",
        t + " • offline fixture MAE (K)",
        [oracle(r) for r in affected],
        [r["id"] for r in affected],
        ["Correct omission", "Unrelated mean", "Full"],
    )
    panel(
        "support",
        "Candidate support • tuning origins",
        [[s["subsets"][h][k + "_supported"] for k in ("low", "high", "both")] for h in names],
        names,
        ["285.95 K", "286.15 K", "Both"],
        fmt=",.0f",
    )
    panel(
        "common",
        "Common support • mutually exclusive tuning counts",
        [[s["common"]["common_" + k] for k in ("low_only", "high_only", "both", "neither")]],
        ["All eight"],
        ["Low only", "High only", "Both", "Neither"],
        fmt=",.0f",
    )
    panel(
        "disagreement",
        "Mean across-model prediction range (K) • all tuning origins",
        [[d[k][t]["range_k"]["mae"] for t in TARGETS] for k in ("low", "high")],
        ["285.95 K", "286.15 K"],
        TARGETS,
    )
