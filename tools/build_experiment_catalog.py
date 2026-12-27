"""Build public research navigation from the curated ledger; never fit or score a model."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def selected_files() -> set[str]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, check=True, capture_output=True,
    )
    return {p for p in result.stdout.decode().split("\0") if p and (ROOT / p).is_file()}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    folder = ROOT / "experiments"
    ledger = json.loads((folder / "studies.json").read_text())
    studies = ledger["studies"]
    files = selected_files()

    def available(relative: str) -> bool:
        return relative in files or any(p.startswith(relative.rstrip("/") + "/") for p in files)

    for study in studies:
        for relative in study["readouts"] + study["code"]:
            if not available(relative):
                raise SystemExit(f"Missing public catalogue source: {relative}")

    units = []
    for base in ("code/research", "code/modeling/worldline_models"):
        for path in sorted((ROOT / base).iterdir()):
            if path.name.startswith(".") or path.name in ("__pycache__", "tests"):
                continue
            relative = path.relative_to(ROOT).as_posix()
            if not available(relative) or not (path.is_dir() or path.suffix == ".py"):
                continue
            related = [s["id"] for s in studies if any(
                relative == p or relative.startswith(p + "/") or p.startswith(relative + "/")
                for p in s["code"]
            )]
            units.append({"path": relative, "kind": "package" if path.is_dir() else "supporting_script", "related_studies": related})
    for relative in sorted(p for p in files if p.startswith("docs/research_examples/") and p.endswith(".py")):
        related = [s["id"] for s in studies if any(relative == p or relative.startswith(p + "/") for p in s["code"])]
        units.append({"path": relative, "kind": "historical_inline_script", "related_studies": related})

    readouts = [{"study": s["id"], "paths": s["readouts"]} for s in studies]
    configs = sorted(p for p in files if p.startswith("config/") and p.endswith(".json"))
    inventory = {
        "schema_version": 2,
        "note": "Public source/configuration inventory, not a count of independent experiments or trained models.",
        "code_units": units, "configs": configs, "readout_directories": readouts,
        "study_records": [s["id"] for s in studies],
        "asset_availability": "experiments/RETENTION.md",
    }
    write_json(folder / "run_inventory.json", inventory)

    overview = ["# Experiment catalogue", "", f"**{len(studies)} study records** preserve completed, negative, corrected and design-only work. A study can include several seeds or comparisons; these counts are not a count of independent trained models.", "", "- [Detailed history and findings](HISTORY.md)", "- [Machine-readable study records](studies.json)", "- [Code, configurations and readout inventory](run_inventory.json)", "- [Model and data requirements](ASSETS.md)", "- [Reproduction limits](RETENTION.md)", "- [Experiment workflow](../docs/guides/EXPERIMENT_WORKFLOW.md)", "- [New experiment template](TEMPLATE.md)", "", "Historical numerical findings are reported from their saved readouts. Generating this catalogue checks navigation; it does not retrain models or independently reproduce every result.", "", "| ID | Study | Recorded status |", "|---|---|---|"]
    history = ["# Research history", "", "Generated from `studies.json`. Edit the curated record, then run `make catalog`. Failed and superseded findings remain visible. Scores from different populations and targets cannot be ranked directly. Read [asset availability](RETENTION.md) before attempting a historical replay.", ""]
    for study in studies:
        result_path = f"experiments/results/{study['id']}"
        if available(result_path) and result_path not in study["readouts"]:
            study["readouts"].append(result_path)
        record = ROOT / f"docs/experiments/{study['id']}.md"
        record.parent.mkdir(parents=True, exist_ok=True)
        content = [f"# {study['id']} — {study['title']}", "", f"**Status:** {study['status'].replace('_', ' ')}. {study['evidence_scope']}", "", study["narrative"], "", "## Implementation and evidence", ""]
        content += [f"- [{p}](../../{p})" for p in study["code"] + study["readouts"] if p != f"docs/experiments/{study['id']}.md"]
        record.write_text("\n".join(content) + "\n")
        overview.append(f"| [{study['id']}](HISTORY.md#{study['id'].lower()}) | {study['title']} | {study['status'].replace('_', ' ')} |")
        history += [f"<a id=\"{study['id'].lower()}\"></a>", f"## {study['id']} — {study['title']}", "", f"**Recorded status:** {study['status'].replace('_', ' ')}. {study['evidence_scope']}", "", study["narrative"], "", "Code and primary readouts:", ""]
        history += [f"- [{relative}](../{relative})" for relative in study["code"] + study["readouts"]]
        history.append("")
    overview += ["", f"The source inventory covers {len(units)} research code units, {len(configs)} JSON configurations, {len(readouts)} dated readout directories and {len(studies)} study records.", "", "The catalogue keeps stopped and completed campaigns distinct.", ""]
    write_json(folder / "studies.json", ledger)
    (folder / "README.md").write_text("\n".join(overview))
    (folder / "HISTORY.md").write_text("\n".join(history))

    assets = """# Model and data requirements

Source code and small research records are versioned. Large assets are kept outside Git.

| Work | Required local assets |
|---|---|
| Saved-model application | The selected delivery under `artifacts/research/worldline_final_corrected_2026-11-17_v2/delivery/`, company metadata and an admitted serving input snapshot |
| E25 forecast attribution | The 172 exact inputs listed in `experiments/results/E25/FROZEN_INPUTS.json`, plus the corresponding scored/interval outputs |
| Earlier studies | The data, manifests and model artifacts specified by each study's protocol and readout |

Use [getting started](../docs/guides/GETTING_STARTED.md) for the application and [reproduction limits](RETENTION.md) for historical work. Some original fitting arrays and checkpoints are unavailable. A source checkout alone cannot reproduce every historical result.

Checkpoint copies, repaired heads, seeds and fitting trajectories are not interchangeable with independent experiments. Scientific conclusions come from the declared comparison and readout, not directory or file counts.
"""
    (folder / "ASSETS.md").write_text(assets)
    research = ["# Research code", "", "Implementations and supporting tools for the [25-stage research catalogue](../../experiments/README.md). Internal package names preserve their historical identity.", "", "| Package or script | Related studies |", "|---|---|"]
    for unit in units:
        if not unit["path"].startswith("code/research/"):
            continue
        label = unit["path"].removeprefix("code/research/")
        related = ", ".join(unit["related_studies"]) or "Supporting audit/data tool"
        research.append(f"| [{label}]({label}) | {related} |")
    research += ["", "Read the study protocol and [asset requirements](../../experiments/RETENTION.md) before launching a run. Source-only CI does not execute historical training campaigns.", ""]
    (ROOT / "code/research/README.md").write_text("\n".join(research))
    print(f"Catalogued {len(studies)} studies and {len(units)} public research code units.")


if __name__ == "__main__":
    main()
