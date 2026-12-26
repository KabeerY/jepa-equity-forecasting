"""Frozen physical response estimates, purged outcomes and matched comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .core import (
    ARMS,
    CANDIDATES,
    CONTROLS,
    METRICS,
    conditional_metrics,
    date_average,
    fit_window,
    moving_interval,
    stage_origins,
)
from .financial import asof_issue, matured_packet

PROJECT = Path(__file__).resolve().parents[3]
RUN = PROJECT / "artifacts/research/response_persistence_2026-11-14_v1"
LEGACY = PROJECT / "artifacts/research/company_response_v3_1_2026-11-13_v1"
PROTOCOL = PROJECT / "docs/proposals/2026-11-14-response-persistence/PROTOCOL.md"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finite(x):
    if isinstance(x, dict):
        return {str(k): finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    if isinstance(x, np.ndarray):
        return finite(x.tolist())
    if isinstance(x, np.generic):
        return finite(x.item())
    return None if isinstance(x, float) and not np.isfinite(x) else x


def save(name, value):
    (RUN / name).write_text(
        json.dumps(finite(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def freeze():
    RUN.mkdir(parents=True, exist_ok=True)
    files = [
        *(
            Path(__file__).parent / name
            for name in (
                "__init__.py",
                "core.py",
                "financial.py",
                "run.py",
                "simulate.py",
            )
        ),
        PROJECT / "code/research/tests/test_response_persistence.py",
        PROTOCOL,
    ]
    identity = {str(p.relative_to(PROJECT)): sha(p) for p in sorted(files)}
    path = RUN / "protocol_and_code.json"
    if path.exists():
        prior = json.loads(path.read_text())
        assert prior["files"] == identity, (
            "Frozen computation changed: record a new version"
        )
    else:
        snapshot = RUN / "source_snapshot"
        snapshot.mkdir()
        for p in files:
            shutil.copyfile(p, snapshot / p.name)
        save(
            "protocol_and_code.json",
            {
                "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "files": identity,
                "neural_optimizer_updates": 0,
                "financial_evidence": "inspected development only",
                "original_manifest_sha256": sha(LEGACY / "final_manifest.json"),
                "original_data_manifest_sha256": sha(
                    LEGACY / "inputs_final/manifest.json"
                ),
            },
        )


def load_stage(stage):
    with np.load(RUN / f"{stage}.npz", allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def collect(data, stage, ids, end):
    storage = {}

    def keep(key, value):
        storage.setdefault(key, []).append(value)

    center, unit = (
        np.asarray(data.stats["factor_center"]),
        np.asarray(data.stats["factor_scale"]),
    )
    for i, origin in enumerate(ids):
        t = int(origin)
        state = asof_issue(data, t)
        r, f, mask = matured_packet(data, t, end)
        mask &= state["issued_valid"][:, None]
        scores, support = conditional_metrics(
            state["beta"], state["risk"], r, f, mask, center
        )
        common = support.all(1) & state["issued_valid"]
        valid = np.broadcast_to(common[:, None], support.shape).copy()
        future_beta = np.full((len(data.asset_ids), 2, 3), np.nan)
        gamma = np.full((len(data.asset_ids), 2), np.nan)
        energy = np.zeros_like(gamma)
        delta = state["beta"][ARMS.index("RECENT60")] - state["beta"][0]
        for b in range(2):
            sl = slice(b * 30, (b + 1) * 30)
            for j in np.flatnonzero(common):
                y = np.where(mask[j, sl], r[j, sl], np.nan)
                estimate = fit_window(f[sl], y, unit)
                if estimate is not None:
                    future_beta[j, b] = estimate.beta
                x = (f[sl] - center) @ delta[j]
                resid = y - (f[sl] - center) @ state["beta"][0, j]
                ok = np.isfinite(resid) & np.isfinite(x)
                den = np.sum(x[ok] ** 2)
                if den > 1e-15:
                    gamma[j, b] = np.sum(x[ok] * resid[ok]) / den
                    energy[j, b] = den / state["risk"][j] ** 2
        years = np.array([s[:4] == "2018" for s in data.sessions[t + 1 : t + 61]])
        stress_mask = mask & years[None]
        stress, stress_support = conditional_metrics(
            state["beta"], state["risk"], r, f, stress_mask, center, minimum=1
        )
        stress_valid = stress_support & valid
        for key, val in state.items():
            keep(key, val)
        for key, val in {
            "origins": t,
            "scores": scores,
            "valid": valid,
            "daily_valid": mask,
            "future_returns": r,
            "future_factors": f,
            "future_beta": future_beta,
            "gamma": gamma,
            "gamma_energy": energy,
            "stress_scores": stress,
            "stress_valid": stress_valid,
            "stress_daily_valid": stress_mask,
        }.items():
            keep(key, val)
        if i % 100 == 0:
            print(
                json.dumps(
                    {
                        "stage": stage,
                        "issue": data.sessions[t],
                        "done": i,
                        "total": len(ids),
                    }
                ),
                flush=True,
            )
    result = {k: np.asarray(v) for k, v in storage.items()}
    np.savez_compressed(RUN / f"{stage}.npz", **result)
    return result


def summarize(stage, group, threshold):
    result = {}
    for subset, extra in (
        ("all", np.ones_like(stage["issued_valid"], bool)),
        ("flagged", stage["statistic"] > threshold),
    ):
        valid = stage["valid"] & extra[..., None]
        means = date_average(stage["scores"], valid, group)
        stress = date_average(
            stage["stress_scores"], stage["stress_valid"] & extra[..., None], group
        )
        arms = {}
        for a, name in enumerate(ARMS):
            arms[name] = {
                "blocks": [
                    {
                        k: float(np.nanmean(means[:, a, b, m]))
                        for m, k in enumerate(METRICS)
                    }
                    for b in range(2)
                ],
                "future_2018_blocks": [
                    {
                        k: float(np.nanmean(stress[:, a, b, m]))
                        for m, k in enumerate(METRICS)
                    }
                    for b in range(2)
                ],
            }
        result[subset] = {
            "arms": arms,
            "issuer_blocks": (valid & group[None, :, None]).sum((0, 1)).tolist(),
            "future_2018_issuer_blocks": (
                stage["stress_valid"] & extra[..., None] & group[None, :, None]
            )
            .sum((0, 1))
            .tolist(),
            "issued_issuer_dates": int(
                (stage["issued_valid"] & group[None] & extra).sum()
            ),
            "scored_issuer_dates": int((valid.all(-1) & group[None]).sum()),
            "dates": int(np.isfinite(means[:, 0, :, 0]).any(1).sum()),
        }
    return result


def select(fit, selection, fit_assets):
    ds = date_average(selection["scores"], selection["valid"], fit_assets)
    criterion = np.nanmean(ds[..., 0], axis=(0, 2))
    chosen = min(CANDIDATES, key=lambda a: criterion[ARMS.index(a)])
    control = min(CONTROLS, key=lambda a: criterion[ARMS.index(a)])
    stats = fit["statistic"][fit["issued_valid"] & fit_assets[None]]
    receipt = {
        "candidate": chosen,
        "updated_control": control,
        "selection_mean_nll": dict(zip(ARMS, criterion.tolist(), strict=True)),
        "issue_only_flag_threshold": float(np.quantile(stats, 0.95, method="higher")),
        "selection_targets_matured_by": "2016-06-30",
        "fixed_before_later_score": True,
        "fit_file_sha256": sha(RUN / "fit.npz"),
        "selection_file_sha256": sha(RUN / "select.npz"),
    }
    save("selection.json", receipt)
    return receipt


def comparisons(stage, fit_assets, receipt):
    ds = date_average(stage["scores"], stage["valid"], fit_assets)
    candidate = ARMS.index(receipt["candidate"])
    output = {}
    for control in dict.fromkeys(("OLD252", receipt["updated_control"])):
        c = ARMS.index(control)
        blocks = []
        for b in range(2):
            record = {}
            for m, name in enumerate(METRICS[:2]):
                difference = ds[:, candidate, b, m] - ds[:, c, b, m]
                record[name] = {
                    str(length): moving_interval(
                        difference, stage["origins"], length=length
                    )
                    for length in (30, 60, 120)
                }
                record[name]["relative_improvement"] = (
                    float(
                        1
                        - np.nanmean(ds[:, candidate, b, m])
                        / np.nanmean(ds[:, c, b, m])
                    )
                    if m == 1
                    else None
                )
            blocks.append(record)
        output[control] = blocks
    return output


def gates(score, summary, paired, receipt):
    support = summary["all"]["scored_issuer_dates"] / max(
        1, summary["all"]["issued_issuer_dates"]
    )

    def improves(control):
        for b in paired[control]:
            v = b["normalized_squared_error"]
            ci = v["60"].get("interval95")
            if not (
                v["relative_improvement"] >= 0.01
                and ci
                and ci[1] < 0
                and v["60"]["effective_blocks"] >= 3
            ):
                return False
        return True

    arms = summary["all"]["arms"][receipt["candidate"]]
    stress_counts = summary["all"]["future_2018_issuer_blocks"]
    coverage = all(0.75 <= v["coverage80"] <= 0.85 for v in arms["blocks"])
    stress = all(
        n >= 200 and 0.75 <= v["coverage80"] <= 0.85
        for n, v in zip(stress_counts, arms["future_2018_blocks"], strict=True)
    )
    return {
        "common_support_fraction": support,
        "development_persistence": bool(support >= 0.8 and improves("OLD252")),
        "incremental_over_updated_control": bool(
            support >= 0.8
            and improves(receipt["updated_control"])
            and coverage
            and stress
        ),
        "coverage_qualification": coverage,
        "future_2018_coverage_qualification": stress,
        "fresh_financial_confirmation": False,
        "new_neural_campaign_authorized": False,
    }


def marginal(data, score, receipt):
    from worldline_models.company_response_v3_1.evaluation import crps
    from worldline_models.company_response_v3_1.scenarios import sample

    names = list(
        dict.fromkeys(
            (
                receipt["candidate"],
                receipt["updated_control"],
                "OLD252",
                "EWMA_TOTAL_RISK",
            )
        )
    )
    values = []
    flags = []
    units = np.asarray(data.stats["metric_scale"])
    center = np.asarray(data.stats["factor_center"])
    for d, origin in enumerate(score["origins"]):
        t = int(origin)
        f, e = sample(data, [t], 0, count=256, seed=61113071)
        f, e = f[0].double().numpy(), e[0].double().numpy()
        labels = data.targets(t)
        valid = labels["horizon_valid"] & score["issued_valid"][d, :, None]
        row = []
        for arm in names:
            sigma = score["risk"][d]
            if arm == "EWMA_TOTAL_RISK":
                h = data.features(t)
                r, ok = h["stock"][..., 0], h["stock_observed"][..., 0]
                w = np.exp2(-np.arange(125, -1, -1) / 20) * ok
                sigma = np.sqrt(
                    (20 * data.stats["pooled_scale"] ** 2 + (w * r * r).sum(-1))
                    / (20 + w.sum(-1))
                )
                daily = sigma[None, :, None] * e[:, :, :20]
            else:
                beta = score["beta"][d, ARMS.index(arm)]
                daily = (
                    np.einsum("shf,nf->snh", f[:, :20] - center, beta)
                    + sigma[None, :, None] * e[:, :, :20]
                )
            draws = np.cumprod(1 + daily.clip(-1), axis=-1)[..., [0, 4, 19]] - 1
            row.append(crps(draws, labels["returns"]) / units)
        values.append(row)
        flags.append(valid)
    values, flags = np.asarray(values), np.asarray(flags)
    out = {}
    for label, group in (
        ("fit_issuers", data.fit_assets),
        ("heldout_issuers", ~data.fit_assets),
    ):
        masked = flags & group[None, :, None]
        bydate = np.divide(
            np.where(masked[:, None], values, 0).sum(2),
            masked.sum(1)[:, None],
            out=np.full((len(values), len(names), 3), np.nan),
            where=masked.sum(1)[:, None] > 0,
        )
        out[label] = {
            name: {
                "normalized_crps": float(np.nanmean(bydate[:, a])),
                "by_horizon": np.nanmean(bydate[:, a], axis=0).tolist(),
            }
            for a, name in enumerate(names)
        }
    np.savez_compressed(
        RUN / "marginal_score.npz", values=values, valid=flags, origins=score["origins"]
    )
    save(
        "marginal_summary.json",
        {
            "models": names,
            "results": out,
            "scenario_draws": 256,
            "same_issued_risk_except_original_ewma_total_return_rule": True,
            "original_selection_unchanged": "EWMA",
            "support_differs_from_original_286_date_score": True,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=("financial", "simulations"), default="financial"
    )
    args = parser.parse_args()
    freeze()
    if args.phase == "simulations":
        from .simulate import run

        run(json.loads((LEGACY / "inputs_final/manifest.json").read_text())["stats"])
        return
    from worldline_models.company_response_v3_1.data import CompanyData

    data = CompanyData(PROJECT, LEGACY / "inputs_final")
    assert not any(s[:4] == "2021" for s in data.sessions)
    stages = {}
    endpoints = {
        "fit": (data.protocol["formation"], data.protocol["fit_through"]),
        **{key: tuple(data.protocol[key]) for key in ("select", "calibrate", "score")},
    }
    meta = {}
    receipt = None
    for name, (start, end) in endpoints.items():
        ids = stage_origins(data.sessions, start, end)
        if (RUN / f"{name}.npz").exists():
            stages[name] = load_stage(name)
        else:
            stages[name] = collect(data, name, ids, end)
        assert np.array_equal(stages[name]["origins"], ids)
        meta[name] = {
            "origins": len(ids),
            "first_issue": data.sessions[ids[0]],
            "last_issue": data.sessions[ids[-1]],
            "last_source_maturity": data.sessions[ids[-1] + 61],
            "stage_end": end,
        }
        if name == "select":
            if (RUN / "selection.json").exists():
                receipt = json.loads((RUN / "selection.json").read_text())
                assert receipt["selection_file_sha256"] == sha(RUN / "select.npz")
            else:
                receipt = select(stages["fit"], stages["select"], data.fit_assets)
            print(json.dumps({"selection_frozen": receipt}), flush=True)
    output = {
        "scope": "inspected historical development; no fresh confirmation",
        "arms": ARMS,
        "metrics": METRICS,
        "stages": meta,
        "data_hash": data.version_hash,
        "selection": receipt,
        "security_ids": data.asset_ids,
        "issuer_ids": data.issuer_ids,
        "symbols": data.stocks.symbols,
        "fit_assets": data.fit_assets,
        "sessions": data.sessions,
        "results": {},
    }
    for stage, values in stages.items():
        output["results"][stage] = {
            label: summarize(values, group, receipt["issue_only_flag_threshold"])
            for label, group in (
                ("fit_issuers", data.fit_assets),
                ("heldout_issuers", ~data.fit_assets),
            )
        }
    paired = comparisons(stages["score"], data.fit_assets, receipt)
    output["paired_comparisons"] = paired
    output["gates"] = gates(
        stages["score"], output["results"]["score"]["fit_issuers"], paired, receipt
    )
    save("financial_results.json", output)
    marginal(data, stages["score"], receipt)
    print(
        json.dumps({"financial_complete": True, "gates": output["gates"]}), flush=True
    )


if __name__ == "__main__":
    main()
