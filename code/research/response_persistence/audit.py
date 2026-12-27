"""Independently verify the saved as-of estimates, labels and conditional scores."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
from scipy.stats import t as student

from .core import ARMS, CANDIDATES, CONTROLS, date_average, stage_origins
from .financial import asof_issue, matured_packet
from .run import LEGACY, PROJECT, RUN, freeze, load_stage, save, sha


def main():
    from worldline_models.company_response_v3_1.data import CompanyData

    freeze()
    receipt = json.loads((RUN / "selection.json").read_text())
    assert receipt["fit_file_sha256"] == sha(RUN / "fit.npz")
    assert receipt["selection_file_sha256"] == sha(RUN / "select.npz")
    data = CompanyData(PROJECT, LEGACY / "inputs_final")
    assert (
        data.version_hash
        == "09019bd6ac352c2ae7acb82c20ac5089b0054a26796fbd84509b3dff8343eed2"
    )
    boundaries = {
        "fit": (data.protocol["formation"], data.protocol["fit_through"]),
        **{k: tuple(data.protocol[k]) for k in ("select", "calibrate", "score")},
    }
    scores_checked = 0
    density_discrepancies = []
    states_checked = 0
    labels_checked = 0
    issues = 0
    rng = np.random.default_rng(141114501)
    for stage, (start, end) in boundaries.items():
        d = load_stage(stage)
        ids = d["origins"]
        np.testing.assert_array_equal(ids, stage_origins(data.sessions, start, end))
        assert all(data.sessions[i + 61] <= end for i in ids)
        assert np.array_equal(d["valid"][..., 0], d["valid"][..., 1])
        assert not (d["valid"][..., 0] & ~d["issued_valid"]).any()
        assert (
            (
                d["daily_valid"].reshape(len(ids), len(data.asset_ids), 2, 30).sum(-1)
                >= 24
            )
            | ~d["valid"]
        ).all()
        issues += len(ids)
        for pos in sorted(
            set([0, len(ids) - 1, *rng.integers(0, len(ids), size=3).tolist()])
        ):
            t = int(ids[pos])
            current = asof_issue(data, t)
            for k in current:
                np.testing.assert_allclose(
                    current[k], d[k][pos], rtol=0, atol=0, equal_nan=True
                )
            states_checked += 1
            r, f, valid = matured_packet(data, t, end)
            np.testing.assert_allclose(
                r, d["future_returns"][pos], rtol=0, atol=0, equal_nan=True
            )
            np.testing.assert_array_equal(f, d["future_factors"][pos])
            np.testing.assert_array_equal(
                valid & d["issued_valid"][pos, :, None], d["daily_valid"][pos]
            )
            labels_checked += 1
        eligible = np.argwhere(d["valid"])
        for row in eligible[
            rng.choice(len(eligible), size=min(80, len(eligible)), replace=False)
        ]:
            pos, j, b = map(int, row)
            a = int(rng.integers(len(ARMS)))
            sl = slice(b * 30, (b + 1) * 30)
            mask = d["daily_valid"][pos, j, sl]
            y = d["future_returns"][pos, j, sl][mask]
            f = d["future_factors"][pos, sl][mask] - np.asarray(
                data.stats["factor_center"]
            )
            mu = f @ d["beta"][pos, a, j]
            sigma = d["risk"][pos, j]
            nll = -student.logpdf(y, 7, loc=mu, scale=sigma * np.sqrt(5 / 7)).mean()
            mse = np.mean(((y - mu) / sigma) ** 2)
            bound = student.ppf(0.9, 7) * sigma * np.sqrt(5 / 7)
            cover = np.mean(abs(y - mu) <= bound)
            mae = np.mean(abs(y - mu))
            stored = d["scores"][pos, a, j, b]
            density_discrepancies.append(abs(stored[0] - nll))
            assert density_discrepancies[-1] <= 1e-6
            np.testing.assert_allclose(
                stored[1:],
                [mse, cover, mae],
                rtol=1e-12,
                atol=1e-12,
            )
            scores_checked += 1
    selected = load_stage("select")
    criterion = np.nanmean(
        date_average(selected["scores"], selected["valid"], data.fit_assets)[..., 0],
        axis=(0, 2),
    )
    assert receipt["candidate"] == min(
        CANDIDATES, key=lambda a: criterion[ARMS.index(a)]
    )
    assert receipt["updated_control"] == min(
        CONTROLS, key=lambda a: criterion[ARMS.index(a)]
    )
    initial = json.loads((RUN / "financial_results.json").read_text())
    corrected = json.loads((RUN / "financial_results_uncertainty_v2.json").read_text())
    for key, value in initial.items():
        if key not in ("paired_comparisons", "gates"):
            assert corrected[key] == value, key
    assert corrected["analysis_revision"]["original_results_sha256"] == sha(
        RUN / "financial_results.json"
    )
    assert corrected["analysis_revision"]["correction_source_sha256"] == sha(
        PROJECT / "code/research/response_persistence/uncertainty.py"
    )
    from .simulate import TEST_SEED, WORLDS, monitor, panel

    simulated_replays = 0
    for world in WORLDS:
        with np.load(RUN / f"simulation_{world}.npz", allow_pickle=False) as archive:
            for k in (0, 255):
                factors, returns, onset = panel(data.stats, TEST_SEED + k, world)
                statistic, persistence = monitor(
                    factors, returns, np.asarray(data.stats["factor_scale"])
                )
                np.testing.assert_allclose(
                    statistic, archive["statistic"][k], rtol=0, atol=0, equal_nan=True
                )
                np.testing.assert_allclose(
                    persistence,
                    archive["persistence"][k],
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
                assert onset == archive["onsets"][k]
                simulated_replays += 1
    assert "19 passed" in (RUN / "final_tests.log").read_text()
    legacy = subprocess.run(
        [
            sys.executable,
            "-B",
            "code/research/seal_company_response_v3_1.py",
            "--verify",
        ],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        check=True,
    )
    original = json.loads(legacy.stdout)
    assert original["status"] == "passed"
    assert not any(s[:4] == "2021" for s in data.sessions)
    save(
        "verification.json",
        {
            "status": "passed",
            "asof_state_replays": states_checked,
            "original_position_label_replays": labels_checked,
            "independent_student_density_checks": scores_checked,
            "unknown_onset_monitoring_replays": simulated_replays,
            "uncertainty_revision_preserves_selection_scores_and_estimands": True,
            "regression_tests": 19,
            "maximum_density_normalizer_rounding_difference": max(
                density_discrepancies
            ),
            "density_absolute_tolerance": 1e-6,
            "all_purged_issue_dates": issues,
            "future_packets_disjoint": True,
            "same_issued_risk_for_all_conditional_arms": True,
            "selection_reproduced": True,
            "original_seal": original,
            "reserved_2021_absent": True,
            "neural_optimizer_updates": 0,
            "protocol_and_code_sha256": sha(RUN / "protocol_and_code.json"),
            "scope": "Computational audit; financial evidence remains inspected development.",
        },
    )
    print(
        json.dumps(
            {
                "audit": "passed",
                "independent_scores": scores_checked,
                "asof_replays": states_checked,
                "issues": issues,
            }
        )
    )


if __name__ == "__main__":
    main()
