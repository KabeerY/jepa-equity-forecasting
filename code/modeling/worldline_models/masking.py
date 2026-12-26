from __future__ import annotations

from dataclasses import dataclass

import torch

from worldline_models.ontology import FeatureOntology


@dataclass(frozen=True, slots=True)
class MaskedView:
    values: torch.Tensor
    artificial_mask: torch.Tensor
    recipe: str


class FinanceMasker:
    """Availability-safe, ontology-aware masks for per-session JEPA pretraining."""

    def __init__(
        self,
        ontology: FeatureOntology,
        *,
        random_min: float = 0.15,
        random_max: float = 0.30,
        recipes: tuple[str, ...] | None = None,
        seed: int = 17,
    ) -> None:
        self.ontology = ontology
        self.random_min = random_min
        self.random_max = random_max
        self.recipes = recipes or (
            "random",
            "lineage",
            "family",
            "cross_family",
            "slow_state",
        )
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self._cursor = 0

    def next_recipe(self) -> str:
        recipe = self.recipes[self._cursor % len(self.recipes)]
        self._cursor += 1
        return recipe

    def _choose_group(
        self,
        groups: list[tuple[int, ...]],
        batch_size: int,
        feature_count: int,
    ) -> torch.Tensor:
        result = torch.zeros((batch_size, feature_count), dtype=torch.bool)
        choices = torch.randint(len(groups), (batch_size,), generator=self.generator)
        for group_index, group in enumerate(groups):
            rows = choices.eq(group_index)
            if rows.any():
                row_indices = torch.where(rows)[0]
                result[row_indices[:, None], torch.tensor(group)[None, :]] = True
        return result

    def make(
        self,
        values: torch.Tensor,
        natural_missing: torch.Tensor,
        *,
        recipe: str | None = None,
    ) -> MaskedView:
        if values.ndim != 2 or natural_missing.shape != values.shape:
            raise ValueError("values and natural_missing must both be [batch, features]")
        recipe = recipe or self.next_recipe()
        batch_size, feature_count = values.shape
        observed = ~natural_missing.detach().cpu().bool()

        if recipe == "random":
            rates = torch.empty(batch_size, 1).uniform_(
                self.random_min,
                self.random_max,
                generator=self.generator,
            )
            mask = torch.rand((batch_size, feature_count), generator=self.generator) < rates
        elif recipe == "lineage":
            groups = [
                group for group in self.ontology.lineage_to_indices.values() if len(group) > 1
            ]
            groups = groups or list(self.ontology.lineage_to_indices.values())
            mask = self._choose_group(groups, batch_size, feature_count)
        elif recipe == "family":
            mask = self._choose_group(
                list(self.ontology.family_to_indices.values()), batch_size, feature_count
            )
        elif recipe == "cross_family":
            groups = list(self.ontology.family_to_indices.values())
            mask = self._choose_group(groups, batch_size, feature_count)
            mask |= self._choose_group(groups, batch_size, feature_count)
        elif recipe == "slow_state":
            preferred = "fundamentals" if self.ontology.domain == "stock" else "macro_context"
            group = self.ontology.family_to_indices.get(preferred)
            if group is None:
                group = next(iter(self.ontology.family_to_indices.values()))
            mask = torch.zeros((batch_size, feature_count), dtype=torch.bool)
            mask[:, list(group)] = True
        else:
            raise ValueError(f"unknown mask recipe: {recipe}")

        mask &= observed
        # Every row must have at least one knowable target; natural absence is never a target.
        empty_rows = ~mask.any(dim=1)
        for row in torch.where(empty_rows)[0].tolist():
            candidates = torch.where(observed[row])[0]
            if len(candidates):
                choice = candidates[
                    torch.randint(len(candidates), (1,), generator=self.generator).item()
                ]
                mask[row, choice] = True
        mask = mask.to(values.device)
        return MaskedView(values=values.masked_fill(mask, 0.0), artificial_mask=mask, recipe=recipe)


class TemporalMaskFactory:
    """Reusable M4 mask definitions; intentionally not applied inside M1/M2."""

    @staticmethod
    def causal_tail(shape: tuple[int, int, int], tail: int, device: torch.device) -> torch.Tensor:
        batch, time, features = shape
        if not 0 < tail < time:
            raise ValueError("tail must be between 1 and time-1")
        mask = torch.zeros((batch, time, features), dtype=torch.bool, device=device)
        mask[:, -tail:, :] = True
        return mask

    @staticmethod
    def time_family_block(
        shape: tuple[int, int, int],
        family_indices: tuple[int, ...],
        start: int,
        length: int,
        device: torch.device,
    ) -> torch.Tensor:
        batch, time, features = shape
        if start < 0 or length <= 0 or start + length > time:
            raise ValueError("invalid temporal block")
        mask = torch.zeros((batch, time, features), dtype=torch.bool, device=device)
        mask[:, start : start + length, list(family_indices)] = True
        return mask


class ObjectMaskFactory:
    """Whole-stock masking for the cross-sectional event predictor, separate from M1 masks."""

    def __init__(
        self,
        *,
        minimum_fraction: float = 0.30,
        maximum_fraction: float = 0.50,
        seed: int = 41,
    ) -> None:
        if not 0.0 < minimum_fraction <= maximum_fraction < 1.0:
            raise ValueError("object-mask fractions must satisfy 0 < minimum <= maximum < 1")
        self.minimum_fraction = minimum_fraction
        self.maximum_fraction = maximum_fraction
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def make(self, available: torch.Tensor) -> torch.Tensor:
        if available.ndim != 2:
            raise ValueError("available must have shape [batch, nodes]")
        available_cpu = available.detach().bool().cpu()
        result = torch.zeros_like(available_cpu)
        for row in range(len(available_cpu)):
            candidates = torch.where(available_cpu[row])[0]
            if len(candidates) < 2:
                continue
            fraction = float(
                torch.empty(1).uniform_(
                    self.minimum_fraction,
                    self.maximum_fraction,
                    generator=self.generator,
                )
            )
            target_count = max(1, min(len(candidates) - 1, round(len(candidates) * fraction)))
            permutation = torch.randperm(len(candidates), generator=self.generator)
            result[row, candidates[permutation[:target_count]]] = True
        return result.to(available.device)
