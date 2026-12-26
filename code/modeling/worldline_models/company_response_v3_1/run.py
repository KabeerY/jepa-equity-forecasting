"""Local command interface; never imported by dashboard refresh or prediction actions."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import CompanyData
from .training import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "train", "preflight", "campaign", "evaluate"])
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument(
        "--run", type=Path, default=Path("artifacts/research/company_response_v3_1_2026-11-13_v1")
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arm", choices=["D", "K", "FIXED", "EMA", "MULTI"], default="K")
    parser.add_argument("--seed", type=int, default=61111)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--price-only", action="store_true")
    args = parser.parse_args()
    run = args.run if args.run.is_absolute() else args.project / args.run
    data = CompanyData(args.project, run / "inputs_final")
    if args.command == "train":
        output = args.output or run / "fits" / args.arm / f"seed_{args.seed}"
        fit(
            data,
            output,
            args.arm,
            args.seed,
            args.steps,
            args.device,
            price_only=args.price_only,
            stop_after=args.stop_after,
            campaign_gate=run / "campaign_gate.json",
        )
    elif args.command == "preflight":
        from .preflight import run as preflight

        preflight(data, run / "preflight")
    elif args.command == "campaign":
        from .campaign import launch

        launch(args.project, run)
    elif args.command == "evaluate":
        from .campaign import score_campaign

        score_campaign(data, run)


if __name__ == "__main__":
    main()
