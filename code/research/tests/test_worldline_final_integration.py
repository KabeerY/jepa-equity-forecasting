"""Bounded, temporary end-to-end checks; no later financial outcomes opened."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from worldline_final import classical, evaluation, fit, ipca, readouts
from worldline_final.common import CONFIG, RUN, read, setup
from worldline_final.data import Dataset
from worldline_final.features import raw_batch
from worldline_final.readouts import CompactHead, Design


class SmallData:
    def __init__(self, source, rows, role):
        self.data = {k: np.asarray(v[rows]).copy() for k, v in source.data.items()}
        self.data["role"] = np.full(len(rows), role, dtype="U32")
        self.data["date_index"] = np.arange(len(rows)) // 16
        self.data["date_weight"] = np.ones(len(rows), np.float32)
        self.data["issue"] = 600 + self.data["date_index"]
        self.group_weights = np.ones((len(rows), 8), np.float32)
        self.source, self.view, self.fold = source.source, "R", "fit_fixture"

    def __len__(self):
        return len(self.data["role"])


@pytest.fixture(scope="module")
def small():
    setup(161160)
    source = Dataset("fit", "R")
    eligible = np.flatnonzero(
        (source.data["role"] == "fit") & source.data["teacher_mask"]
    )
    a, b = eligible[1000:1128], eligible[2000:2128]
    train, validation = (
        SmallData(source, a, "fit"),
        SmallData(source, b, "issuer_validation"),
    )
    x_train, x_validation = raw_batch(source, a), raw_batch(source, b)
    return train, validation, x_train, x_validation


def test_real_compact_head_resume_and_pause_are_exact(tmp_path, monkeypatch, small):
    train, validation, x, z = small
    monkeypatch.setattr(readouts, "RUN", tmp_path)
    (tmp_path / "target_normalization.json").write_text(
        (RUN / "target_normalization.json").read_text()
    )
    parent = {"seed": 161160}
    # A small shared bypass is enough to exercise the actual optimizer/export.
    dx, dz = Design(x[:, :20]), Design(z[:, :20])
    readouts.fit_nonlinear(
        "full", parent, train, validation, dx, dz, passes=2, device="cpu"
    )
    readouts.fit_nonlinear(
        "resumed", parent, train, validation, dx, dz, passes=1, device="cpu"
    )
    readouts.fit_nonlinear(
        "resumed", parent, train, validation, dx, dz, passes=2, device="cpu"
    )

    def state(name):
        return torch.load(
            tmp_path / "readouts" / (name + "_nonlinear") / "resume.pt",
            weights_only=False,
        )

    uninterrupted, resumed = state("full"), state("resumed")
    assert uninterrupted["updates"] == resumed["updates"] == 2
    assert uninterrupted["records"] == resumed["records"]
    for key, value in uninterrupted["model"].items():
        torch.testing.assert_close(value, resumed["model"][key], rtol=0, atol=0)
    monkeypatch.setattr(fit, "STOP_REQUESTED", True)
    with pytest.raises(InterruptedError):
        readouts.fit_nonlinear(
            "paused", parent, train, validation, dx, dz, passes=1, device="cpu"
        )
    assert state("paused")["cursor"] == 0 and state("paused")["updates"] == 0
    monkeypatch.setattr(fit, "STOP_REQUESTED", False)
    readouts.fit_nonlinear(
        "paused", parent, train, validation, dx, dz, passes=1, device="cpu"
    )
    assert state("paused")["updates"] == 1
    head = CompactHead(20)
    head.load_state_dict(uninterrupted["model"])
    features = torch.tensor(z[:, :20])
    first = head(features, torch.zeros((len(z), 6)))
    second = head(features, torch.ones((len(z), 6)) * 3)
    torch.testing.assert_close(first[:, :5], second[:, :5], rtol=0, atol=0)
    assert (first[:, 5] - second[:, 5]).abs().max() > 0


def test_real_tree_and_latent_factor_pipelines_are_finite_and_marginals_ignore_future(
    tmp_path, monkeypatch, small
):
    train, validation, x, z = small
    cfg = read(CONFIG)
    cfg.update(
        tree_configurations=cfg["tree_configurations"][:1],
        tree_iterations=2,
        ipca_ranks=[1],
        ipca_max_iterations=2,
    )
    local_config = tmp_path / "config.json"
    local_config.write_text(json.dumps(cfg))
    monkeypatch.setattr(classical, "RUN", tmp_path)
    monkeypatch.setattr(classical, "CONFIG", local_config)
    monkeypatch.setattr(ipca, "CONFIG", local_config)
    monkeypatch.setattr(ipca, "raw_cache", lambda data: x if data is train else z)
    models, records = classical.tree_fit(train, validation, x, z)
    assert len(models) == len(records) == 1
    prediction = classical.tree_predict(models[0], validation, z)
    changed = copy.copy(validation)
    changed.data = {k: v.copy() for k, v in validation.data.items()}
    changed.data["condition"] *= 3
    altered = classical.tree_predict(models[0], changed, z)
    np.testing.assert_array_equal(prediction[:, :5], altered[:, :5])
    fitted = ipca.fit(train, 1)
    parameters, aux = ipca.predict(fitted, validation)
    assert fitted["latent_factors_estimated"] and fitted["iterations"] <= 2
    assert all(np.isfinite(value).all() for value in (*parameters, aux))
    assert np.min(parameters[2]) > 0


def test_calibration_excludes_protected_and_scoring_includes_all_four_roles(
    tmp_path, monkeypatch, small
):
    _, validation, _, _ = small
    data = copy.copy(validation)
    data.data = {k: v.copy() for k, v in validation.data.items()}
    roles = np.array(
        ["fit", "issuer_validation", "issuer_holdout", "protected_original_cohort"]
    )
    data.data["role"] = np.tile(roles, len(data) // 4)
    count = int(data.data["date_index"].max()) + 1
    sessions = np.full(700, "2018-01-02", dtype="U10")
    sessions[600 : 600 + count] = np.arange(
        "2023-01-03", np.datetime64("2023-01-03") + count, dtype="datetime64[D]"
    ).astype(str)
    data.source = SimpleNamespace(sessions=sessions)
    data.fold = "development_fixture"
    sigma = np.asarray(data.data["sigma_daily"])
    scale = (sigma[:, None] * np.sqrt([1, 5, 20]))[..., None].astype(np.float32)
    parameters = (np.ones_like(scale), np.zeros_like(scale), scale)
    first = evaluation.calibration(parameters, data)
    altered = copy.copy(data)
    altered.data = {k: v.copy() for k, v in data.data.items()}
    hidden = np.isin(
        altered.data["role"], ["issuer_holdout", "protected_original_cohort"]
    )
    altered.data["target"][hidden] = 100
    assert evaluation.calibration(parameters, altered) == first
    aux = np.column_stack(
        (np.zeros(len(data)), data.data["log_risk"], data.data["activity"])
    )
    monkeypatch.setattr(evaluation, "RUN", tmp_path)
    monkeypatch.setattr(evaluation, "Dataset", lambda *args, **kwargs: data)
    result = evaluation.benchmark_record("fixture", lambda _: (parameters, aux), "R")
    assert set(result["roles"]) == set(roles)
    assert all(result["roles"][role]["raw"]["rows"] == len(data) // 4 for role in roles)


def test_finished_seal_verifies_status_and_external_files(tmp_path, monkeypatch):
    project = tmp_path / "project"
    run = project / "run"
    run.mkdir(parents=True)
    report = project / "docs/research_examples/2026-11-16/final_campaign"
    report.mkdir(parents=True)
    (report / "README.md").write_text("fixture report\n")
    (run / "parent_ledger.json").write_text(json.dumps({"parents": {"fixture": {}}}))
    (run / "readout_ledger.json").write_text(json.dumps({"fits": {"fixture": {}}}))
    monkeypatch.setattr(evaluation, "RUN", run)
    monkeypatch.setattr(evaluation, "PROJECT", project)
    evaluation.seal_phase1()
    assert evaluation.verify_phase1()["status"] == "verified"
    (run / "CURRENT_STATUS.json").write_text("{}")
    with pytest.raises(AssertionError):
        evaluation.verify_phase1()
