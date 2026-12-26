from __future__ import annotations

import argparse
import json
from datetime import date

import uvicorn

from worldline_api.features import FeatureStoreBuilder
from worldline_api.pipeline import WorldlinePipeline
from worldline_api.settings import get_settings


def _date(value: str) -> date:
    return date.fromisoformat(value)


def main() -> None:
    parser = argparse.ArgumentParser(prog="worldline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    serve = subparsers.add_parser("serve", help="Run the local FastAPI service")
    serve.add_argument("--reload", action="store_true")
    run = subparsers.add_parser("run", help="Run ingestion synchronously")
    run.add_argument("--as-of", type=_date)
    run.add_argument("--force", action="store_true")
    run.add_argument("--include-fundamentals", action="store_true")
    features = subparsers.add_parser("features", help="Build the frozen Layer 2 feature store")
    features.add_argument("--as-of", type=_date)
    features.add_argument("--force", action="store_true")
    args = parser.parse_args()
    settings = get_settings()

    if args.command == "serve":
        uvicorn.run(
            "worldline_api.app:app",
            host=settings.api_host,
            port=settings.api_port,
            reload=args.reload,
        )
        return

    if args.command == "features":
        result = FeatureStoreBuilder(settings).build(
            requested_as_of=args.as_of,
            force=args.force,
        )
        print(json.dumps(result, indent=2, default=str))
        return

    result = WorldlinePipeline(settings).run(
        requested_as_of=args.as_of,
        force=args.force,
        include_fundamentals=args.include_fundamentals,
        progress=lambda stage, completed, total, message: print(
            f"[{stage}] {completed}/{total} {message}", flush=True
        ),
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
