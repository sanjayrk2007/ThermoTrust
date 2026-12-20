"""C01 minimal Alpha FMU smoke test: warm-up + three 300-second steps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from plant.adapter import (
    COMMUNICATION_INTERVAL_S,
    DEFAULT_MANIFEST_PATH,
    AlphaFMUAdapter,
    fmi_status_label,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a warm-up and three 300s Alpha FMU co-simulation steps."
    )
    parser.add_argument(
        "--alpha",
        type=Path,
        required=True,
        help="Path to the local pinned AlphaDataCenterCooling repository.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to alpha_resources.json manifest.",
    )
    parser.add_argument(
        "--start-time",
        type=float,
        default=300.0,
        help="Simulation timestamp (s) at the end of the 300s warm-up (default: 300).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=3,
        help="Number of 300s steps to run after warm-up (default: 3).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional local JSON path for evaluator outputs (e.g. artifacts/c01_smoke.json).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = []

    with AlphaFMUAdapter(
        alpha_dir=args.alpha,
        manifest_path=args.manifest,
        step_size=COMMUNICATION_INTERVAL_S,
    ) as adapter:
        obs = adapter.reset(
            start_time=args.start_time,
            warmup=True,
            preload_steps=args.steps,
        )
        snap = adapter.evaluator_snapshot()
        records.append(
            {
                "phase": "warmup",
                "observation": obs,
                "evaluator": snap,
            }
        )
        print(
            f"phase=warmup time_s={obs['time_s']:.1f} "
            f"fmi_status={snap['fmi_status']} ({snap['fmi_status_label']}) "
            f"Tchw_supply_K={obs['Tchw_supply']:.6f}"
        )

        for idx in range(1, args.steps + 1):
            obs = adapter.step()
            snap = adapter.evaluator_snapshot()
            phase = f"step_{idx}"
            records.append(
                {
                    "phase": phase,
                    "observation": obs,
                    "evaluator": snap,
                }
            )
            print(
                f"phase={phase} time_s={obs['time_s']:.1f} "
                f"fmi_status={snap['fmi_status']} ({snap['fmi_status_label']}) "
                f"Tchw_supply_K={obs['Tchw_supply']:.6f}"
            )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_revision": adapter.manifest["source_revision"],
            "communication_interval_s": COMMUNICATION_INTERVAL_S,
            "start_time_s": args.start_time,
            "steps": args.steps,
            "records": records,
        }
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved local evaluator output to {args.output}")


if __name__ == "__main__":
    main()
