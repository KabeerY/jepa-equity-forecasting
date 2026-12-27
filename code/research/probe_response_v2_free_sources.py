"""Bounded public price-source probes, saved as unqualified acquisition evidence.

No accounts, credentials, paid endpoints, messages or financial optimization.
The Sina decoder is the upstream AKShare constant, run in a bounded JS context.
Only requested non-reserved dates leave the decoder as candidate records.
"""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "data/raw/response_v2/free_source_probes_2026-11-12"
SAMPLES = (
    ("DNOW", "106.DNOW", "20140602", "20140829"),
    ("LMCK", "105.LMCK", "20140724", "20141017"),
    ("LBRDA", "105.LBRDA", "20141103", "20150204"),
    ("LBRDK", "105.LBRDK", "20141103", "20150204"),
    ("FWONK", "105.FWONK", "20140724", "20141017"),
    ("USG", "106.USG", "20180102", "20180327"),
    ("DTV", "105.DTV", "20150720", "20150727"),
    ("WBC", "106.WBC", "20190102", "20190329"),
    ("DISH", "105.DISH", "20230103", "20230331"),
    ("NOV", "106.NOV", "20180102", "20180327"),
    ("WMT", "106.WMT", "20180102", "20180327"),
    ("SPY", "107.SPY", "20180102", "20180327"),
    ("TLT", "105.TLT", "20180102", "20180327"),
    ("HYG", "107.HYG", "20180102", "20180327"),
    ("LQD", "107.LQD", "20180102", "20180327"),
    ("MEG", "106.MEG", "20141215", "20141224"),
)
SINA = {"DNOW", "LMCK", "LBRDA", "LBRDK", "USG", "DTV", "WBC", "DISH"}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def retrieve(url: str, path: Path) -> tuple[bytes, dict]:
    # A completed probe is replayed from its local raw snapshot, not re-requested.
    metadata = path.with_suffix(path.suffix + ".retrieval.json")
    if path.exists() and metadata.exists():
        body, record = path.read_bytes(), json.loads(metadata.read_text())
        if record["url"] != url or record["sha256"] != hashlib.sha256(body).hexdigest():
            raise ValueError("Public probe snapshot changed")
        return body, record
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}
    )
    with urllib.request.urlopen(request, timeout=18) as response:
        body = response.read(8_000_001)
        if len(body) > 8_000_000:
            raise ValueError("Bounded public response exceeded eight MB")
        record = {
            "url": url,
            "status": response.status,
            "content_type": response.headers.get("Content-Type"),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        }
    path.write_bytes(body)
    save_json(metadata, record)
    return body, record


def eastmoney(item):
    symbol, code, start, end = item
    params = dict(
        secid=code, klt="101", fqt="0", beg=start, end=end, lmt=5000,
        fields1="f1,f2,f3,f4,f5,f6",
        fields2="f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
    )
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get?" + urllib.parse.urlencode(params)
    path = OUTPUT / f"eastmoney_{code}_{start}_{end}.json"
    result = {"provider": "eastmoney", "symbol_hint": symbol, "requested": [start, end]}
    try:
        raw, metadata = retrieve(url, path)
        data = json.loads(raw).get("data") or {}
        rows = data.get("klines") or []
        if any(not start <= row[:10].replace("-", "") <= end for row in rows):
            raise ValueError("Provider ignored the bounded date request")
        result.update(
            retrieval=metadata, rows=len(rows), first=rows[:1], last=rows[-1:],
            returned_code=data.get("code"), returned_name=data.get("name"),
            returned_market=data.get("market"),
        )
    except Exception as error:
        result["error"] = str(error)
    time.sleep(0.3)
    return result


def sina(item, decoder: Path):
    symbol, _, start, end = item
    path = OUTPUT / f"sina_{symbol}_encoded.txt"
    result = {"provider": "sina", "symbol_hint": symbol, "requested": [start, end]}
    try:
        raw, metadata = retrieve("https://finance.sina.com.cn/staticdata/us/" + symbol, path)
        literal = raw.decode("utf-8").split("=", 1)[1].strip().rstrip(";")
        encoded = json.loads(literal)
        if not isinstance(encoded, str):
            raise ValueError("Expected a public encoded price series")
        payload = OUTPUT / f"sina_{symbol}_decode_request.json"
        save_json(payload, {"encoded": encoded, "start": start, "end": end})
        # JS has no require/process/network binding. This is data decoding only;
        # no experiment features, scalers, labels, arrays or losses are constructed.
        javascript = """
const fs = require('fs'), vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const request = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const context = vm.createContext({payload: request.encoded},
    {codeGeneration: {strings: false, wasm: false}});
vm.runInContext(source, context, {timeout: 2000});
const rows = vm.runInContext('d(payload)', context, {timeout: 5000}) || [];
const result = [];
for (const row of rows) {
    const date = typeof row.date === 'string' ? row.date.slice(0, 10)
        : new Date(row.date).toISOString().slice(0, 10);
    if (date.startsWith('2021')) continue;
    const day = date.replaceAll('-', '');
    if (day >= request.start && day <= request.end) result.push({...row, date});
}
process.stdout.write(JSON.stringify(result));
"""
        response = subprocess.run(
            ["node", "--max-old-space-size=128", "-e", javascript, str(decoder), str(payload)],
            capture_output=True, text=True, check=True, timeout=10,
        )
        rows = json.loads(response.stdout)
        candidate = OUTPUT / f"sina_{symbol}_{start}_{end}_unqualified.json"
        save_json(candidate, rows)
        result.update(
            retrieval=metadata, rows=len(rows), first=rows[:1], last=rows[-1:],
            candidate_file=str(candidate.relative_to(PROJECT)),
            candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
        )
    except Exception as error:
        # Error stdout/stderr can contain the public encoded payload, so save a
        # bounded diagnostic without printing source or price history wholesale.
        result["error"] = str(error)[:400]
    time.sleep(0.3)
    return result


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    url = "https://raw.githubusercontent.com/akfamily/akshare/main/akshare/stock/cons.py"
    source, metadata = retrieve(url, OUTPUT / "akshare_cons.py")
    tree = ast.parse(source.decode())
    decoder = OUTPUT / "upstream_sina_decoder.js"
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "zh_js_decode" for target in node.targets
        ):
            decoder.write_text(ast.literal_eval(node.value))
            break
    if not decoder.exists():
        raise ValueError("Upstream source no longer contains its literal price decoder")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(eastmoney, SAMPLES):
            results.append(result)
            print(json.dumps({k: v for k, v in result.items() if k != "retrieval"}), flush=True)
        futures = [pool.submit(sina, item, decoder) for item in SAMPLES if item[0] in SINA]
        for future in futures:
            result = future.result()
            results.append(result)
            print(json.dumps({k: v for k, v in result.items() if k != "retrieval"}), flush=True)
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "scope": "free public source acquisition probes; not qualified financial inputs",
        "owner_constraints": {"paid_services": False, "contact_anyone": False},
        "financial_optimization_enabled": False,
        "symbol_identity_verified": False,
        "raw_units_use_and_clock_policy_qualified": False,
        "decoder_source": metadata,
        "decoder_sha256": hashlib.sha256(decoder.read_bytes()).hexdigest(),
        "reserved_year_handling": "date-range requests exclude 2021; Sina's raw transport "
        "may contain encoded 2021, but only requested non-reserved records are emitted; "
        "no experiment arrays are built",
        "probes": results,
    }
    save_json(OUTPUT / "probe_results.json", report)


if __name__ == "__main__":
    main()
