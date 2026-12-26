"""Exercise finite scheduling and the real parent checkpoint/export path."""

import json

import numpy as np

from worldline_final import campaign, fit
from worldline_final.common import read
from worldline_final.data import Dataset
from worldline_final.metrics import validate


def test_extension_uses_three_paired_observable_curves_and_two_pass_window():
    def status(scores):
        return {
            "curves": [
                {"serving_score": score, "response_score": 1.0} for score in scores
            ]
        }

    old = [1.0] * 10
    assert not campaign.should_extend({"arm": [status(old + [0.997, 0.996])] * 3}, 12)
    yes = campaign.should_extend({"arm": [status(old + [0.99, 0.992])] * 3}, 12)
    assert len(yes) == 1 and yes[0]["criterion"] == "serving_score"
    # A stale early minimum does not qualify a late recovery as progress.
    assert not campaign.should_extend(
        {"arm": [status([0.9] + [1.0] * 9 + [0.99, 0.98])] * 3}, 12
    )


def test_real_parent_exports_12_passes_then_reuses_without_more_updates(
    tmp_path, monkeypatch
):
    data = Dataset("fit", "R")
    ids = np.flatnonzero(data.data["role"] == "fit")[1000:1016]
    monkeypatch.setattr(fit, "RUN", tmp_path)
    (tmp_path / "F0").mkdir()
    for name in ("F0/PASS.json", "implementation_freeze.json", "data_manifest.json"):
        (tmp_path / name).write_text(json.dumps({}))
    monkeypatch.setattr(fit, "fit_dataset", lambda *args: (data, ids))
    monkeypatch.setattr(
        fit,
        "validate",
        lambda model, selection, device: validate(
            model,
            selection,
            device,
            ids=np.flatnonzero(selection.data["role"] == "issuer_validation")[:16],
        ),
    )
    item = fit.identity("R", "SUP", 161160)
    result = fit.train_to(item, 12, "F0_discarded_controller_test", device="cpu")
    assert result["completed_passes"] == 12 and result["optimizer_updates"] == 12
    folder = tmp_path / "parents" / fit.parent_id(item)
    assert (folder / "resume.pt").exists() and (folder / "best_serving.pt").exists()
    assert (folder / "best_response.pt").exists()
    old = (folder / "resume.pt").stat().st_mtime_ns
    reused = fit.train_to(item, 12, "another_stage", device="cpu")
    assert reused["optimizer_updates"] == 12
    assert (folder / "resume.pt").stat().st_mtime_ns == old
    ledger = read(tmp_path / "parent_ledger.json")
    assert len(ledger["parents"]) == 1
    assert len(ledger["parents"][fit.parent_id(item)]["stages"]) == 2
