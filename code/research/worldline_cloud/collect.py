"""Download a completed private batch through the published numeric-session API."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

PROJECT = Path(__file__).resolve().parents[3]
RUN = PROJECT / "artifacts/research/worldline_final_2026-11-16_v1"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def collect(session, plan_path, filename, local_batch=None):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiDownloadKernelOutputZipRequest, ApiGetKernelSessionLogsStreamRequest,
    )
    plan = json.loads(Path(plan_path).read_text())
    expected = {j["parent"] for group in plan.values() for j in group["jobs"]}
    folder = RUN / "cloud_downloads" / str(session)
    folder.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        request = ApiGetKernelSessionLogsStreamRequest()
        request.kernel_session_id = session
        request.wait_for_logs_url_seconds = 1
        logs = client.kernels.kernels_api_client.get_kernel_session_logs_stream(request)
        logs.raise_for_status()
        if "text/event-stream" in logs.headers.get("Content-Type", "").lower():
            raise RuntimeError("The requested batch is still running")
        events = logs.json()
        logs.close()
        text = "\n".join(str(event.get("data", "")) for event in events)
        (folder / "completed_session.log").write_text(text)
        proof = None
        for line in text.splitlines():
            try:
                value = json.loads(line)
                if value.get("status") == "complete" and value.get("completed_fits") == len(expected):
                    proof = value
            except (ValueError, AttributeError):
                pass
        if not proof or Path(proof["results"]).name != filename:
            raise RuntimeError("Missing expected successful batch/export proof")
        archive = folder / "kaggle_output.zip"
        if local_batch is not None:
            batch = folder / filename
            shutil.copyfile(local_batch, batch)
        elif not archive.exists():
            request = ApiDownloadKernelOutputZipRequest()
            request.kernel_session_id = session
            response = client.kernels.kernels_api_client.download_kernel_output_zip(request)
            response.raise_for_status()
            temporary = archive.with_suffix(".tmp.zip")
            with temporary.open("wb") as f:
                for data in response.iter_content(1024 * 1024):
                    if data:
                        f.write(data)
            response.close()
            temporary.replace(archive)
        if local_batch is None:
            batch = folder / filename
            with zipfile.ZipFile(archive) as z:
                matches = [m for m in z.infolist() if Path(m.filename).name == filename]
                if len(matches) != 1 or matches[0].file_size > 1024**3:
                    raise RuntimeError("Expected one bounded result archive")
                with z.open(matches[0]) as src, batch.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        if sha(batch) != proof["sha256"]:
            raise RuntimeError("Result archive differs from the saved-run checksum")
        staged = folder / "verified_download"
        staged.mkdir(exist_ok=True)
        allowed = {n + ".zip" for n in expected} | {"CUDA_QUALIFICATION_PASS.json", "gpu0.log", "gpu1.log"}
        with zipfile.ZipFile(batch) as z:
            if set(z.namelist()) != allowed:
                raise RuntimeError("Unexpected batch result contents")
            z.extractall(staged)
        receipt = {"session_id": session, "batch": filename, "sha256": sha(batch),
                   "expected_parents": sorted(expected), "downloaded_parents": len(expected),
                   "stage_folder": str(staged), "published_to_canonical_inbox": False,
                   "download_method": "browser download" if local_batch else "numeric-session SDK"}
        (folder / "DOWNLOAD_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--session", type=int, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--filename", required=True)
    p.add_argument("--local-batch", type=Path)
    a = p.parse_args()
    collect(a.session, a.plan, a.filename, a.local_batch)
