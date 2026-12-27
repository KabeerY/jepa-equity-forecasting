"""Reconcile canonical OHLCV to pinned provider bytes, not a provenance checkbox."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from .schema import digest

FIELDS = ("open", "high", "low", "close", "volume")


def verify_raw_quotes(project: Path, frame, sources: list[dict], identities: list[dict]) -> dict:
    required = {"source_id", "raw_source_file", "security_id", "session", *FIELDS}
    if required - set(frame):
        raise ValueError("Raw quote links missing: " + str(sorted(required - set(frame))))
    source_map = {v["source_id"]: v for v in sources}
    total, files = 0, []
    for (source_id, relative), group in frame.groupby(
        ["source_id", "raw_source_file"], dropna=False
    ):
        source = source_map[source_id]
        matches = [v for v in source["raw_files"] if v["file"] == relative]
        if len(matches) != 1:
            raise ValueError("Canonical bars reference an absent/ambiguous raw source")
        record = matches[0]
        path = (project / relative).resolve()
        if (
            not path.is_relative_to(project.resolve())
            or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]
        ):
            raise ValueError("Raw price bytes changed")
        provider = source["provider"]
        wanted = {}
        for _, row in group.iterrows():
            intervals = [
                v
                for v in identities
                if v["security_id"] == row.security_id
                and v["effective_from"] <= row.session <= v["effective_through"]
            ]
            if len(intervals) != 1:
                raise ValueError("Raw quote has no unique dated identity")
            symbol = intervals[0]["source_symbols"][source_id]
            if provider != "quandl_wiki" and record["symbol"] != symbol:
                raise ValueError("Provider request symbol differs from the dated security identity")
            key = (symbol, str(row.session))
            if key in wanted:
                raise ValueError("Multiple canonical securities map to one raw quote")
            wanted[key] = row[list(FIELDS)].to_numpy(float)
        observed = {}

        def admit(symbol, day, values, requested=wanted, found=observed):
            key = (symbol, day)
            if key not in requested:
                return
            if key in found:
                raise ValueError("Ambiguous duplicate raw provider quote")
            found[key] = np.asarray(values, dtype=float)

        if provider == "quandl_wiki":
            if record["kind"] != "wiki_csv_zip":
                raise ValueError("Wrong WIKI raw-record kind")
            symbols = {key[0].encode() for key in wanted}
            with zipfile.ZipFile(path) as archive, archive.open("WIKI_PRICES.csv") as stream:
                header = next(stream).decode().strip().split(",")
                for line in stream:
                    prefix = line.split(b",", 2)
                    if len(prefix) < 3 or prefix[0] not in symbols:
                        continue
                    key = (prefix[0].decode(), prefix[1].decode())
                    if key not in wanted:
                        continue
                    raw = dict(zip(header, next(csv.reader([line.decode().strip()])), strict=True))
                    admit(*key, [raw[name] for name in FIELDS])
        elif provider in ("alpaca", "eodhd"):
            if provider == "alpaca" and (
                record.get("feed") != "sip" or source.get("feed") != "sip"
            ):
                raise ValueError(
                    "Consolidated historical quotes require explicit SIP, "
                    "not a default/IEX fallback"
                )
            if record["kind"] != "daily_prices_json":
                raise ValueError("Wrong raw JSON record kind")
            if int(record["from"][:4]) <= 2021 <= int(record["to"][:4]):
                raise ValueError("Provider requests must exclude the 2021 reserve before decoding")
            raw = json.loads(path.read_text())
            if provider == "alpaca":
                raw = raw.get("bars")
                names = ("o", "h", "l", "c", "v")
            else:
                names = FIELDS
            if not isinstance(raw, list):
                raise ValueError("Provider response is not a daily-price list")
            for row in raw:
                day = str(row["t" if provider == "alpaca" else "date"])[:10]
                if day[:4] == "2021":
                    raise ValueError("Reserved row in an explicitly nonreserved raw request")
                admit(record["symbol"], day, [row[name] for name in names])
        else:
            raise ValueError("Provider has no verified raw-quote adapter: " + provider)
        if set(observed) != set(wanted):
            raise ValueError(
                f"{len(set(wanted) - set(observed))} canonical bars absent "
                "from referenced raw records"
            )
        for key, value in wanted.items():
            if not np.allclose(value, observed[key], rtol=1e-12, atol=1e-9, equal_nan=False):
                raise ValueError("Canonical OHLCV differs from pinned raw quote: " + str(key))
        total += len(wanted)
        files.append({"file": relative, "sha256": record["sha256"], "checked_quotes": len(wanted)})
    return {
        "checked_quotes": total,
        "raw_files": files,
        "proof_hash": digest(files),
        "transform": "raw provider OHLCV; no implicit split/dividend adjustment",
    }
