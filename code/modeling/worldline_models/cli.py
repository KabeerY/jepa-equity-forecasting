from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from worldline_models.artifacts import export_latent_store
from worldline_models.config import load_config, resolve_path, with_overrides
from worldline_models.data import FeatureStore
from worldline_models.events import EventWindowDataset
from worldline_models.packaging import build_module1_bundle
from worldline_models.smoke import smoke_downstream
from worldline_models.training import screen_regularizers, train_experiment


def main() -> None:
    parser = argparse.ArgumentParser(prog="worldline-models")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name in ("train-m1", "train-m2"):
        command = subparsers.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--project-root", default=".")
        command.add_argument("--output-dir")
        command.add_argument(
            "--regularizer",
            choices=[
                "none",
                "reg_token",
                "sigreg",
                "rdmreg",
                "vicreg",
                "residual_vicreg",
                "redundancy",
                "residual_redundancy",
                "residual_visreg",
            ],
        )
        command.add_argument("--max-steps", type=int)
        command.add_argument("--device")
        command.add_argument("--resume")

    for name in ("screen-m1", "screen-m2"):
        command = subparsers.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--project-root", default=".")
        command.add_argument("--output-dir", required=True)
        command.add_argument("--full-after-screen", action="store_true")
        command.add_argument("--resume-full-if-available", action="store_true")

    inspect = subparsers.add_parser("inspect-store")
    inspect.add_argument("--feature-store", required=True)

    prepare_revision = subparsers.add_parser("prepare-revision")
    prepare_revision.add_argument("--config", required=True)
    prepare_revision.add_argument("--project-root", default=".")
    prepare_revision.add_argument("--output-dir", required=True)

    revision_baselines = subparsers.add_parser("run-revision-baselines")
    revision_baselines.add_argument("--dataset", required=True)
    revision_baselines.add_argument("--output-dir", required=True)
    revision_baselines.add_argument("--allow-exploratory", action="store_true")
    revision_baselines.add_argument("--resume", action="store_true")
    revision_baselines.add_argument("--threads", type=int, default=4)

    for name in ("profile-temporal", "train-temporal", "run-temporal-suite"):
        temporal = subparsers.add_parser(name)
        temporal.add_argument("--config", required=True)
        temporal.add_argument("--dataset")
        temporal.add_argument("--output-dir", required=True)
        temporal.add_argument("--device", default="cpu")
        temporal.add_argument("--resume", action="store_true")
        if name == "train-temporal":
            temporal.add_argument("--arm", choices=list("ABCD"), required=True)
            temporal.add_argument("--seed", type=int, required=True)
            temporal.add_argument("--stop-after-steps", type=int)
        if name == "run-temporal-suite":
            temporal.add_argument("--core-only", action="store_true")

    temporal_eval = subparsers.add_parser("evaluate-temporal")
    temporal_eval.add_argument("--dataset", required=True)
    temporal_eval.add_argument("--run", required=True)
    temporal_eval.add_argument("--device", default="cpu")
    temporal_eval.add_argument("--allow-exploratory", action="store_true")

    bundle = subparsers.add_parser("bundle-m1")
    bundle.add_argument("--project-root", default=".")
    bundle.add_argument("--output", required=True)
    bundle.add_argument("--code-only", action="store_true")
    bundle.add_argument("--variant", choices=["v1", "v2"], default="v1")

    smoke = subparsers.add_parser("smoke-m3-m6")
    smoke.add_argument("--config", required=True)
    smoke.add_argument("--project-root", default=".")

    export = subparsers.add_parser("export-latents")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--project-root", default=".")
    export.add_argument("--output", required=True)
    export.add_argument("--splits", nargs="+", default=["train", "validation"])
    export.add_argument("--allow-test", action="store_true")
    export.add_argument("--device", default="cpu")
    export.add_argument("--batch-size", type=int, default=4096)

    inspect_events = subparsers.add_parser("inspect-event-windows")
    inspect_events.add_argument("--config", required=True)
    inspect_events.add_argument("--project-root", default=".")
    inspect_events.add_argument("--split", choices=["train", "validation", "test"], default="train")
    inspect_events.add_argument("--index", type=int, default=0)
    inspect_events.add_argument("--build-relations", action="store_true")
    inspect_events.add_argument("--allow-test", action="store_true")

    args = parser.parse_args()
    if args.command in {"profile-temporal", "train-temporal", "run-temporal-suite"}:
        from worldline_models.temporal.profiling import profile
        from worldline_models.temporal.suite import run_suite
        from worldline_models.temporal.training import train

        config = json.loads(Path(args.config).read_text())
        dataset = Path(args.dataset or config["dataset"])
        if args.command == "profile-temporal":
            result = profile(config, dataset, Path(args.output_dir) / "device_profile.json")
        elif args.command == "train-temporal":
            result = train(
                config,
                dataset,
                Path(args.output_dir),
                args.arm,
                args.seed,
                args.device,
                resume=args.resume,
                stop_after_steps=args.stop_after_steps,
            )
        else:
            result = run_suite(
                config,
                dataset,
                Path(args.output_dir),
                device=args.device,
                resume=args.resume,
                components=not args.core_only,
            )
    elif args.command == "evaluate-temporal":
        from worldline_models.temporal.training import evaluate

        result = evaluate(
            Path(args.dataset),
            Path(args.run),
            device=args.device,
            allow_exploratory=args.allow_exploratory,
        )
    elif args.command == "prepare-revision":
        from worldline_models.revision.data import prepare

        result = prepare(Path(args.config), Path(args.project_root), Path(args.output_dir))
    elif args.command == "run-revision-baselines":
        from worldline_models.revision.experiment import run_baselines

        result = run_baselines(
            Path(args.dataset),
            Path(args.output_dir),
            allow_exploratory=args.allow_exploratory,
            resume=args.resume,
            threads=args.threads,
        )
    elif args.command == "inspect-store":
        store = FeatureStore.open(args.feature_store)
        result = {
            "root": str(store.root),
            "fingerprint": store.fingerprint(),
            "stock_features": store.ontology("stock").feature_count,
            "context_features": store.ontology("context").feature_count,
        }
    elif args.command == "bundle-m1":
        result = build_module1_bundle(
            args.project_root,
            args.output,
            include_data=not args.code_only,
            variant=args.variant,
        )
    elif args.command == "smoke-m3-m6":
        result = smoke_downstream(load_config(args.config), project_root=args.project_root)
    elif args.command == "export-latents":
        result = export_latent_store(
            args.checkpoint,
            project_root=args.project_root,
            output=args.output,
            splits=tuple(args.splits),
            allow_test=args.allow_test,
            device=args.device,
            batch_size=args.batch_size,
        )
    elif args.command == "inspect-event-windows":
        config = load_config(args.config)
        root = Path(args.project_root).expanduser().resolve()
        store = FeatureStore.open(resolve_path(root, config["data"]["feature_store"]))
        dataset = EventWindowDataset(
            store,
            split=args.split,
            lookback=int(config["data"]["lookback_sessions"]),
            horizons=int(config["data"]["forecast_horizons"]),
            correlation_lookback=int(config["module3"]["correlation_lookback"]),
            correlation_minimum_history=int(config["module3"]["correlation_min_history"]),
            correlation_topk=int(config["module3"]["correlation_topk"]),
            build_relations=args.build_relations,
            allow_test=args.allow_test,
        )
        sample = dataset[args.index]
        result = {
            "event_count": len(dataset),
            "event_date": sample.event_date,
            "universe_mode": sample.universe_mode,
            "research_ready": sample.research_ready,
            "pre_stock_shape": list(sample.pre_stock_values.shape),
            "context_shape": list(sample.context_values.shape),
            "event_context_shape": list(sample.event_context_values.shape),
            "post_stock_shape": list(sample.post_stock_values.shape),
            "pre_node_coverage": float(sample.pre_node_observed.float().mean()),
            "post_node_coverage": float(sample.post_node_observed.float().mean()),
            "relation_edges_at_cutoff": {
                name: int(edges.edge_index.shape[1])
                for name, edges in sample.relations_by_time[-1].items()
            },
        }
    elif args.command.startswith("screen-"):
        config = load_config(args.config)
        expected = "m1" if args.command == "screen-m1" else "m2"
        if config["module"] != expected:
            raise ValueError(f"{args.command} requires a {expected} config")
        result = screen_regularizers(
            config,
            project_root=args.project_root,
            output_dir=args.output_dir,
            full_after_screen=args.full_after_screen,
            resume_full_if_available=args.resume_full_if_available,
        )
    else:
        config = load_config(args.config)
        expected = "m1" if args.command == "train-m1" else "m2"
        if config["module"] != expected:
            raise ValueError(f"{args.command} requires a {expected} config")
        config = with_overrides(
            config,
            regularization__kind=args.regularizer,
            training__max_steps=args.max_steps,
            training__device=args.device,
        )
        output = args.output_dir or os.getenv("WORLDLINE_OUTPUT_DIR")
        result = train_experiment(
            config,
            project_root=args.project_root,
            output_dir=output,
            resume=args.resume,
        )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
