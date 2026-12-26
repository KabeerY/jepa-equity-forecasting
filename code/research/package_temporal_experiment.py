"""Create a private, source-and-derived-data transfer bundle; never uploads anything."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from worldline_models.revision.data import file_hash, write_json

GUIDE = """# WORLDLINE temporal experiment transfer bundle

This archive contains source and the frozen derived ETF case-study data. It contains no API
credentials, raw SEC files, old stock-model checkpoints, or completed neural results. Keep the
derived data private; this package is not a redistribution-license determination.

The experiment has run locally on macOS/CPU. CUDA training has not been validated. The bundle
does not imply that a Colab session or a particular accelerator is available or necessary.

## Colab setup

Upload the archive yourself and extract it into a working directory. In a Colab cell:

```python
import os, zipfile
with zipfile.ZipFile('/content/worldline_temporal_v1.zip') as archive:
    archive.extractall('/content/worldline')
os.chdir('/content/worldline')
```

Install the package, then inspect the actual environment:

```python
%pip install -e code/modeling
import torch
print(torch.__version__, torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

Use a fresh profile directory to verify CPU/CUDA numerical agreement before a training run:

```sh
python -m worldline_models.cli profile-temporal \
  --config config/modeling/temporal_revision_v1.json \
  --output-dir artifacts/research/cuda_profile
```

Choose a durable private output path before training, such as a mounted personal Drive folder.
Writing a checkpoint to the disposable runtime alone does not preserve it. The mount/login is
performed by the user; no credentials or storage authorization are supplied by this bundle.

Start only a needed, declared run, for example:

```sh
python -m worldline_models.cli train-temporal \
  --config config/modeling/temporal_revision_v1.json \
  --arm D --seed 29092026 --device cuda \
  --output-dir /path/to/durable/private/run
```

Add `--resume` for the same run/environment. Model, optimizer, teacher, random state and sampler
cursor are saved periodically. Cross-device/version continuation of an old Mac checkpoint is
currently rejected; use a fresh named CUDA run after parity checks. Record any environment change
and preserve the run manifests, scores and checkpoints outside the temporary runtime.

`requirements-revision-local.txt` records the tested Mac stack; it is not a validated CUDA lock.
The package uses ordinary PyTorch operations. It does not include Mamba-3 or promise T4 support
for Mamba kernels. No foundation-model downloads or paid services are triggered automatically.
"""


def package(root: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    cfg = root / "config/modeling/temporal_revision_v1.json"
    config = json.loads(cfg.read_text())
    dataset = root / config["dataset"]
    files = list((root / "code/modeling/worldline_models").rglob("*.py"))
    files += [p for p in (root / "code/modeling/worldline_models").rglob("README.md")]
    files += list((root / "code/modeling/tests").glob("*.py"))
    files += [
        root / "code/modeling/pyproject.toml",
        root / "code/modeling/requirements-revision-local.txt",
        cfg,
        root / "config/modeling/forecast_revision_v1.json",
    ]
    files += [
        dataset / name
        for name in ("arrays.npz", "origins.parquet", "protocol.json", "manifest.json")
    ]
    records = {str(path.relative_to(root)): file_hash(path) for path in files}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root))
        archive.writestr("RUN_IN_COLAB.md", GUIDE)
        archive.writestr(
            "bundle_manifest.json",
            json.dumps(
                {"files": records, "cuda_validated": False, "contains_secrets": False},
                indent=2,
            ),
        )
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive integrity check failed")
    result = {
        "path": str(output),
        "sha256": file_hash(output),
        "bytes": output.stat().st_size,
        "files": len(files),
        "cuda_validated": False,
        "uploaded": False,
    }
    write_json(output.with_suffix(".manifest.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            package(Path(args.project_root).resolve(), Path(args.output).resolve()),
            indent=2,
        )
    )
