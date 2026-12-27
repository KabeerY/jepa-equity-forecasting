"""Read-only feasibility audit of the two existing, frozen USMPD workbooks.

No price or rate observations are copied into these audit outputs. No model is
fit. The candidate index contains source row locators, clocks and availability
flags; future training must explicitly read the declared source cells.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import openpyxl


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RAW = ROOT / "data/raw/events/usmpd"
SOURCE = RAW / "USMPD_2026-08-29.xlsx"
EXPECTED_SHA256 = "a45c62daa56a2690e71c29ffdd53475220a97a476c3af3ffc172252d9033cca4"
ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")
SHOCK_INPUTS = ["MP1", "MP2", "ED2", "ED3", "ED4"]
CORE_TARGETS = ["UST2Y", "UST5Y", "UST10Y", "SPFUT", "DXY"]
EXTENDED_TARGETS = CORE_TARGETS + ["TIPS5Y", "TIPS10Y", "EURUSD", "USDJPY"]
METADATA = {"Date", "date_time", "SEP", "Unscheduled", "PC"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def write_json(name: str, data: object) -> None:
    (HERE / name).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def write_csv(name: str, rows: list[dict]) -> None:
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def iso_et(stamp: datetime) -> str:
    return stamp.replace(tzinfo=ET).isoformat()


def iso_utc(stamp: datetime) -> str:
    return stamp.replace(tzinfo=ET).astimezone(UTC).isoformat()


def main() -> None:
    source_before = {p.name: digest(p) for p in sorted(RAW.glob("USMPD_2026-08-*.xlsx"))}
    assert digest(SOURCE) == EXPECTED_SHA256, "Frozen source changed; create a new audit version."
    workbook = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
    tables: dict[str, list[dict]] = {}
    sheet_stats = {}
    coverage_rows = []
    for sheet in workbook.worksheets:
        if sheet.title == "README":
            continue
        iterator = sheet.values
        columns = next(iterator)
        rows = [dict(zip(columns, row), source_row=i) for i, row in enumerate(iterator, 2)]
        assert all(isinstance(row["Date"], datetime) for row in rows)
        assert all(isinstance(row["date_time"], datetime) for row in rows)
        assert all(row["Date"].date() == row["date_time"].date() for row in rows)
        assert len({row["Date"] for row in rows}) == len(rows), f"Duplicate {sheet.title} date"
        assert rows == sorted(rows, key=lambda row: row["Date"])
        tables[sheet.title] = rows
        sheet_stats[sheet.title] = {
            "observations": len(rows),
            "columns": len(columns),
            "date_start": rows[0]["Date"].date().isoformat(),
            "date_end": rows[-1]["Date"].date().isoformat(),
            "source_range": f"A1:{openpyxl.utils.get_column_letter(len(columns))}{len(rows) + 1}",
            "clock_counts_eastern": dict(sorted(Counter(row["date_time"].strftime("%H:%M") for row in rows).items())),
            "by_year": dict(sorted(Counter(row["Date"].year for row in rows).items())),
        }
        for name in columns:
            if name in METADATA:
                continue
            good = [row for row in rows if finite(row[name])]
            coverage_rows.append({
                "sheet": sheet.title, "instrument": name, "rows": len(rows),
                "finite": len(good), "missing_or_nonfinite": len(rows) - len(good),
                "zero": sum(row[name] == 0 for row in good),
                "first_finite_date": good[0]["Date"].date().isoformat() if good else "",
                "last_finite_date": good[-1]["Date"].date().isoformat() if good else "",
            })

    st = {row["Date"]: row for row in tables["Statements"]}
    pc = {row["Date"]: row for row in tables["Press Conferences"]}
    me = {row["Date"]: row for row in tables["Monetary Events"]}
    assert set(pc).issubset(st)
    assert set(st) == set(me)
    assert {date for date, row in me.items() if row["PC"] == 1} == set(pc)
    pair_rows = []
    for date, press in pc.items():
        statement = st[date]
        a = statement["date_time"]
        b = press["date_time"]
        update_end = a + timedelta(minutes=20)
        target_start = b - timedelta(minutes=10)
        target_end = b + timedelta(minutes=60)
        gap = int((target_start - update_end).total_seconds() / 60)
        input_ok = all(finite(statement[key]) for key in SHOCK_INPUTS)
        core_ok = all(finite(press[key]) for key in CORE_TARGETS)
        extended_ok = all(finite(press[key]) for key in EXTENDED_TARGETS)
        scheduled = statement["Unscheduled"] == 0
        pair_rows.append({
            "meeting_id": f"USFOMC:{date.date().isoformat()}",
            "date": date.date().isoformat(),
            "year": date.year,
            "statement_source_row": statement["source_row"],
            "press_source_row": press["source_row"],
            "combined_source_row": me[date]["source_row"],
            "SEP": statement["SEP"],
            "unscheduled": statement["Unscheduled"],
            "statement_release_et": iso_et(a),
            "statement_window_start_et": iso_et(a - timedelta(minutes=10)),
            "update_end_et": iso_et(update_end),
            "update_end_utc": iso_utc(update_end),
            "press_start_et": iso_et(b),
            "target_window_start_et": iso_et(target_start),
            "target_window_start_utc": iso_utc(target_start),
            "target_window_end_et": iso_et(target_end),
            "target_window_end_utc": iso_utc(target_end),
            "nominal_gap_minutes": gap,
            "statement_five_inputs_finite": input_ok,
            "press_five_targets_finite": core_ok,
            "press_nine_targets_finite": extended_ok,
            "scheduled_core_candidate": bool(scheduled and input_ok and core_ok and gap >= 0),
            "scheduled_extended_candidate": bool(scheduled and input_ok and extended_ok and gap >= 0),
            "nominal_positive_gap_core": bool(scheduled and input_ok and core_ok and gap > 0),
            "ed_regime": "Eurodollar" if date.year <= 2021 else "SOFR",
            "historical_archive_not_live_publication": True,
        })
    assert all(row["nominal_gap_minutes"] >= 0 for row in pair_rows)

    pair_coverage = []
    for instrument in [c for c in tables["Press Conferences"][0] if c not in METADATA | {"source_row"}]:
        for scheduled_only in (False, True):
            selected = [row for row in pair_rows if not scheduled_only or row["unscheduled"] == 0]
            press_ok = [row for row in selected if finite(pc[datetime.fromisoformat(row["date"])][instrument])]
            joint_ok = [row for row in press_ok if row["statement_five_inputs_finite"]]
            pair_coverage.append({
                "instrument": instrument, "scheduled_only": scheduled_only,
                "paired_meetings": len(selected), "press_finite": len(press_ok),
                "five_statement_inputs_and_press_target_finite": len(joint_ok),
            })

    year_rows = []
    for year in sorted({row["year"] for row in pair_rows}):
        group = [row for row in pair_rows if row["year"] == year]
        year_rows.append({
            "year": year, "all_pairs": len(group),
            "scheduled_pairs": sum(row["unscheduled"] == 0 for row in group),
            "core_complete_scheduled": sum(row["scheduled_core_candidate"] for row in group),
            "extended_complete_scheduled": sum(row["scheduled_extended_candidate"] for row in group),
            "positive_gap_core": sum(row["nominal_positive_gap_core"] for row in group),
        })

    manifest = json.loads((ROOT / "data/manifests/latest.json").read_text())
    source_manifest = [row for row in manifest["sources"] if row["source"] == "usmpd"]
    assert source_manifest[0]["details"]["raw_sha256"] == EXPECTED_SHA256
    formula_book = openpyxl.load_workbook(SOURCE, read_only=True, data_only=False)
    formula_count = sum(cell.data_type == "f" for sheet in formula_book for row in sheet for cell in row)
    source_after = {RAW.joinpath(name).name: digest(RAW / name) for name in source_before}
    assert source_before == source_after

    summary = {
        "audit_date": "2026-10-02", "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": EXPECTED_SHA256, "archive_file_hashes": source_before,
        "raw_files_byte_identical": len(set(source_before.values())) == 1,
        "workbook_internal_update": workbook["README"]["B4"].value,
        "live_site_update_checked": "2026-09-17",
        "formula_cell_count": formula_count, "sheets": sheet_stats,
        "input_columns": SHOCK_INPUTS, "core_target_columns": CORE_TARGETS,
        "extended_target_columns": EXTENDED_TARGETS,
        "paired_meetings": len(pair_rows),
        "scheduled_pairs": sum(row["unscheduled"] == 0 for row in pair_rows),
        "all_five_statement_inputs_finite_pairs": sum(row["statement_five_inputs_finite"] for row in pair_rows),
        "core_complete_scheduled_pairs": sum(row["scheduled_core_candidate"] for row in pair_rows),
        "extended_complete_scheduled_pairs": sum(row["scheduled_extended_candidate"] for row in pair_rows),
        "nominal_positive_gap_core_pairs": sum(row["nominal_positive_gap_core"] for row in pair_rows),
        "gap_minutes_counts_all_pairs": dict(sorted(Counter(row["nominal_gap_minutes"] for row in pair_rows).items())),
        "nonstandard_clock_pairs": [row for row in pair_rows if not (row["statement_release_et"][11:16] == "14:00" and row["press_start_et"][11:16] == "14:30")],
        "source_manifest": source_manifest,
        "read_scope": "Only two raw USMPD XLSX archives and latest ingestion manifest; no ETF arrays or 2021 calibration data opened.",
        "publication_and_latency": "Nominal endpoints are reconstructed from workbook methodology. No per-instrument last-quote timestamps, live dissemination timestamps, historical publication vintages or executable latency are provided.",
        "no_model_fitted": True,
    }
    write_csv("paired_index.csv", pair_rows)
    write_csv("instrument_coverage.csv", coverage_rows)
    write_csv("paired_target_coverage.csv", pair_coverage)
    write_csv("paired_counts_by_year.csv", year_rows)
    write_json("summary.json", summary)
    outputs = ["paired_index.csv", "instrument_coverage.csv", "paired_target_coverage.csv", "paired_counts_by_year.csv", "summary.json"]
    write_json("verification.json", {
        "source_unchanged": source_before == source_after,
        "all_sheet_dates_unique_and_sorted": True,
        "all_row_dates_match_clock_dates": True,
        "press_dates_exactly_match_combined_PC_flags": True,
        "all_press_dates_have_statement": True,
        "all_nominal_paired_windows_nonoverlapping": True,
        "statement_and_combined_dates_match": True,
        "manifest_raw_hash_matches": True,
        "script_sha256": digest(Path(__file__)),
        "output_sha256": {name: digest(HERE / name) for name in outputs},
    })
    print(json.dumps({key: summary[key] for key in [
        "paired_meetings", "scheduled_pairs", "all_five_statement_inputs_finite_pairs",
        "core_complete_scheduled_pairs", "extended_complete_scheduled_pairs",
        "nominal_positive_gap_core_pairs", "gap_minutes_counts_all_pairs",
    ]}, indent=2))


if __name__ == "__main__":
    main()
