from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_HORIZON_SUFFIX = re.compile(r"_(?:1|5|10|20|60|126|252)d$")
_EWMA_SUFFIX = re.compile(r"_hl(?:10|20|60)$")


def _lineage_key(name: str) -> str:
    """Collapse horizon variants without merging economically different families."""

    key = _HORIZON_SUFFIX.sub("", name)
    key = _EWMA_SUFFIX.sub("", key)
    key = key.replace("_change", "").replace("_log_change", "")
    for token in ("realized_volatility", "drawdown", "log_return"):
        if token in key:
            return key.split(token, maxsplit=1)[0] + token
    return key


@dataclass(frozen=True, slots=True)
class FeatureOntology:
    domain: str
    names: tuple[str, ...]
    families: tuple[str, ...]
    family_to_indices: dict[str, tuple[int, ...]]
    lineage_to_indices: dict[str, tuple[int, ...]]

    @classmethod
    def from_registry(cls, path: str | Path, domain: str) -> FeatureOntology:
        if domain not in {"stock", "context"}:
            raise ValueError("domain must be 'stock' or 'context'")
        registry = json.loads(Path(path).read_text())
        specs = registry[domain]
        names = tuple(registry[f"{domain}_feature_order"])
        by_name = {item["name"]: item for item in specs}
        if set(names) != set(by_name):
            raise ValueError(f"{domain} registry and feature order disagree")
        families = tuple(by_name[name]["family"] for name in names)
        family_groups: dict[str, list[int]] = {}
        lineage_groups: dict[str, list[int]] = {}
        for index, (name, family) in enumerate(zip(names, families, strict=True)):
            family_groups.setdefault(family, []).append(index)
            lineage_groups.setdefault(f"{family}:{_lineage_key(name)}", []).append(index)
        # Singletons are still valid targets, but multi-feature lineages receive preference.
        return cls(
            domain=domain,
            names=names,
            families=families,
            family_to_indices={key: tuple(value) for key, value in family_groups.items()},
            lineage_to_indices={key: tuple(value) for key, value in lineage_groups.items()},
        )

    @property
    def feature_count(self) -> int:
        return len(self.names)

    @property
    def family_names(self) -> tuple[str, ...]:
        return tuple(self.family_to_indices)

    def feature_index(self, name: str) -> int:
        return self.names.index(name)
