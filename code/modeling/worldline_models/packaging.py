from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from worldline_models.data import FeatureStore

_IGNORED_BUNDLE_PARTS = {
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "build",
    "dist",
}


def _is_bundle_source(path: Path) -> bool:
    return path.is_file() and not any(
        part in _IGNORED_BUNDLE_PARTS or part.endswith(".egg-info") for part in path.parts
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_module1_bundle(
    project_root: str | Path,
    output: str | Path,
    *,
    include_data: bool = True,
    variant: str = "v1",
) -> dict[str, object]:
    if variant not in {"v1", "v2"}:
        raise ValueError(f"Unsupported Module 1 bundle variant: {variant}")
    root = Path(project_root).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    store = FeatureStore.open(root / "data/processed/feature_store/worldline_layer2_v1_2026-08-27")
    files: list[Path] = []
    modeling = root / "code/modeling"
    files.extend(path for path in modeling.rglob("*") if _is_bundle_source(path))
    files.extend(
        [
            root / f"config/modeling/module1{'_v2' if variant == 'v2' else ''}.json",
            root / "data/manifests/feature_store/worldline_layer2_v1_2026-08-27.json",
            root / "data/manifests/feature_store/latest.json",
        ]
    )
    if include_data:
        files.extend(
            [
                store.root / "stock_values.parquet",
                store.root / "stock_missing_mask.parquet",
                store.root / "stock_availability.parquet",
                store.root / "feature_registry.json",
                store.root / "split_manifest.json",
                store.root / "stock_normalization.json",
                store.root / "entity_availability.parquet",
            ]
        )
    manifest = {
        "bundle_version": 2,
        "module1_variant": variant,
        "created_at": datetime.now(UTC).isoformat(),
        "include_data": include_data,
        "feature_store": store.fingerprint(),
        "files": {},
    }
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        for path in sorted(set(files)):
            if not path.exists():
                raise FileNotFoundError(path)
            relative = path.relative_to(root).as_posix()
            compression = zipfile.ZIP_STORED if path.suffix == ".parquet" else zipfile.ZIP_DEFLATED
            archive.write(path, relative, compress_type=compression)
            manifest["files"][relative] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        archive.writestr(
            "bundle_manifest.json",
            json.dumps(manifest, indent=2),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    temporary.replace(output_path)
    notebook_name = "COLAB_M1_V2.ipynb" if variant == "v2" else "COLAB_START_HERE.ipynb"
    notebook_source = root / "code/modeling/colab" / notebook_name
    notebook_output = output_path.parent / notebook_name
    shutil.copy2(notebook_source, notebook_output)
    result = {
        "path": str(output_path),
        "notebook": str(notebook_output),
        "bytes": output_path.stat().st_size,
        "sha256": _sha256(output_path),
        "include_data": include_data,
        "module1_variant": variant,
        "file_count": len(files),
    }
    output_path.with_suffix(output_path.suffix + ".manifest.json").write_text(
        json.dumps(result, indent=2)
    )
    return result
