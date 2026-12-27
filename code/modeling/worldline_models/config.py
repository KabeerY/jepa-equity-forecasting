from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = json.loads(config_path.read_text())
    config["_config_path"] = str(config_path)
    return config


def with_overrides(config: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    result = deepcopy(config)
    for dotted_key, value in overrides.items():
        if value is None:
            continue
        target = result
        parts = dotted_key.split("__")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return result


def resolve_path(project_root: str | Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(project_root).expanduser().resolve() / path
    return path.resolve()
