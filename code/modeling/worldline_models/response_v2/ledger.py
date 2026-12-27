"""An as-of ledger never substitutes a later revision for an earlier record."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict

from .schema import Observation, digest, timestamp


class ObservationLedger:
    def __init__(self, records: Iterable[Observation]):
        self._records = tuple(records)
        keys: set[tuple] = set()
        for row in self._records:
            key = (row.security_id, row.field, row.session, row.available_at)
            if key in keys:
                raise ValueError("Ambiguous duplicate observation vintage")
            keys.add(key)

    def asof(
        self, cutoff: str, security_ids: Iterable[str], fields: Iterable[str]
    ) -> tuple[Observation, ...]:
        instant = timestamp(cutoff)
        securities, names = set(security_ids), set(fields)
        chosen: dict[tuple, Observation] = {}
        for row in self._records:
            if row.session[:4] == "2021":
                continue
            if row.security_id not in securities or row.field not in names:
                continue
            if timestamp(row.available_at) > instant or timestamp(row.observed_at) > instant:
                continue
            key = (row.security_id, row.field, row.session)
            previous = chosen.get(key)
            if previous is None or timestamp(previous.available_at) < timestamp(row.available_at):
                chosen[key] = row
        return tuple(chosen[key] for key in sorted(chosen))

    def snapshot_hash(self, cutoff: str, securities: Iterable[str], fields: Iterable[str]) -> str:
        return digest([asdict(row) for row in self.asof(cutoff, securities, fields)])

    def close(self, security_id: str, session: str, cutoff: str) -> float:
        rows = self.asof(cutoff, [security_id], ["close"])
        matches = [row for row in rows if row.session == session and row.value is not None]
        if len(matches) != 1:
            raise ValueError(f"unavailable_close:{security_id}:{session}")
        if matches[0].price_basis != "as_traded_unadjusted":
            raise ValueError("adjusted_quote_requires_explicit_vintage_adapter")
        return float(matches[0].value)
