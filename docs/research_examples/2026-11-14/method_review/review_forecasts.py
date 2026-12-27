"""Interchange physical readouts and measure the final student/teacher on common support."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from worldline_models.company_response_v3_1.campaign import SEEDS, load_model
from worldline_models.company_response_v3_1.data import CompanyData
from worldline_models.company_response_v3_1.evaluation import crps, safe_mean
from worldline_models.company_response_v3_1.objectives import tensor_batch
from worldline_models.company_response_v3_1.scenarios import sample
from worldline_models.company_response_v3_1.teacher import packet_targets


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
RUN = PROJECT / "artifacts/research/company_response_v3_1_2026-11-13_v1"
COMBINATIONS = ("K_K", "EMA_K", "K_EMA", "EMA_EMA", "K_anchor", "EMA_anchor")
BEHAVIORS = (
    "log_residual_variation",
    "downside_variation",
    "drawdown",
    "five_return",
    "twenty_return",
)


class PacketErrors:
    """Average each error over eligible stocks/directions within a date and then dates."""

    def __init__(self):
        self.rows = {}

    def record(self, name, error, weight):
        den = weight.sum().item()
        if den > 0:
            self.rows.setdefault(name, []).append(
                float((error * weight).sum().item() / den)
            )

    def measure(self, model, state, target):
        student, behavior = model.codes(state, target["queries"])
        teacher, teacher_b = model.teacher(
            target["packet"], target["mask"], target["queries"]
        )
        td = (teacher - model.code_direction_center) / model.code_direction_scale
        error = td - student
        # The readout acts on raw codes. Express its row in normalized student coordinates.
        row = model.direction_decoder.weight[0] * model.code_direction_scale
        row = row / torch.linalg.vector_norm(row)
        weights = target["weights"]
        self.record("code_total_squared", error.square().sum(-1), weights)
        self.record("code_decoder_visible_squared", (error @ row).square(), weights)
        forecast = model.direction_decoder(
            student * model.code_direction_scale + model.code_direction_center
        )[..., 0]
        measured = model.direction_decoder(teacher)[..., 0]
        truth = target["slopes"]
        for name, prediction in (
            ("teacher", measured),
            ("student", forecast),
            ("zero", 0.0),
        ):
            self.record(name + "_slope_mse", (prediction - truth).square(), weights)
        measured_b = model.behavior_decoder(teacher_b)
        forecast_b = model.behavior_decoder(
            behavior * model.code_behavior_scale + model.code_behavior_center
        )
        for j, field in enumerate(BEHAVIORS):
            mask = target["behavior_mask"][..., j].to(student.dtype)
            for name, prediction in (
                ("teacher", measured_b[..., j]),
                ("student", forecast_b[..., j]),
                ("fit_center", 0.0),
            ):
                self.record(
                    name + "_" + field,
                    (prediction - target["behavior"][..., j]).square(),
                    mask,
                )

    def result(self):
        means = {k: float(np.mean(v)) for k, v in self.rows.items()}
        means["code_fraction_decoder_invisible"] = (
            1 - means["code_decoder_visible_squared"] / means["code_total_squared"]
        )
        return means


def score_matrices(data, arm, seed, stage):
    folder = RUN / "scores" / arm / f"seed_{seed}"
    with np.load(folder / f"{stage}.npz", allow_pickle=False) as archive:
        return archive["origins"], archive["values"][..., 0], archive["valid"]


@torch.no_grad()
def diagnose(data):
    models = {
        s: {
            a: load_model(data, RUN / "fits" / a / f"seed_{s}")[0] for a in ("K", "EMA")
        }
        for s in SEEDS
    }
    units = np.asarray(data.stats["metric_scale"])
    out = {}
    for stage in ("select", "score"):
        origins = data.stages[stage]
        matrices, saved = {}, {}
        teachers = {s: PacketErrors() for s in SEEDS}
        valid = None
        for s in SEEDS:
            for a in ("K", "EMA"):
                ids, values, flags = score_matrices(data, a, s, stage)
                assert np.array_equal(origins, ids)
                if valid is None:
                    valid = flags
                assert np.array_equal(flags, valid)
                saved[s, a] = values
            for mix in COMBINATIONS:
                matrices[s, mix] = np.zeros_like(values)
        for d, origin in enumerate(origins):
            hist = [tensor_batch(data.batch([origin], lead)) for lead in (0, 1)]
            raw = data.labels([origin], training=False)
            actual = raw["returns"][0]
            # Use the same fit-issuer support as the primary F, including for teacher probes.
            labs = tensor_batch(data.labels([origin], training=True))
            for lead, history in enumerate(hist):
                factors, residual = sample(
                    data, [origin], lead, count=256, seed=61113071
                )
                for seed, pair in models.items():
                    states = {a: m.encode(history) for a, m in pair.items()}
                    for mix in COMBINATIONS:
                        a, b = mix.split("_")
                        scale = (
                            history["scale"].clamp_min(1e-4)
                            if b == "anchor"
                            else states[b]["scale"]
                        )
                        state = {"beta": states[a]["beta"], "scale": scale}
                        daily = (
                            pair["K"]
                            .paths(state, factors, residual, lead=lead)[0]
                            .double()
                            .numpy()
                        )
                        terminal = np.cumprod(1 + daily, axis=-1)[..., [0, 4, 19]] - 1
                        matrices[seed, mix][d, lead] = crps(terminal, actual) / units
                    if stage == "score":
                        target = packet_targets(pair["EMA"], labs, hist[1]["beta"])
                        teachers[seed].measure(pair["EMA"], states["EMA"], target)
        mask = valid & data.fit_assets[None, None, :, None]
        rows = {}
        years = np.array([data.sessions[t][:4] for t in origins])
        for s in SEEDS:
            row = {}
            for a in ("K", "EMA"):
                delta = abs(saved[s, a][mask] - matrices[s, a + "_" + a][mask])
                row[a + "_max_endpoint_discrepancy"] = float(delta.max())
                assert delta.max() < 2e-8
            scores = {}
            for mix in COMBINATIONS:
                issuer_mean = safe_mean(matrices[s, mix], mask, axis=2)
                date_mean = safe_mean(
                    issuer_mean, np.isfinite(issuer_mean), axis=(1, 2)
                )
                scores[mix] = float(np.mean(date_mean))
                row[mix + "_by_year"] = {
                    y: float(date_mean[years == y].mean()) for y in sorted(set(years))
                }
                row[mix + "_by_horizon"] = np.nanmean(issuer_mean, axis=(0, 1)).tolist()
            beta = (
                (scores["EMA_K"] - scores["K_K"])
                + (scores["EMA_EMA"] - scores["K_EMA"])
            ) / 2
            scale = (
                (scores["K_EMA"] - scores["K_K"])
                + (scores["EMA_EMA"] - scores["EMA_K"])
            ) / 2
            rows[s] = (
                row | scores | {"beta_contribution": beta, "scale_contribution": scale}
            )
        avg = {
            k: float(np.mean([r[k] for r in rows.values()]))
            for k in (*COMBINATIONS, "beta_contribution", "scale_contribution")
        }
        out[stage] = {"dates": len(origins), "mean": avg, "seeds": rows}
        if stage == "score":
            out[stage]["teacher_by_seed"] = {s: t.result() for s, t in teachers.items()}
        print(stage, avg, flush=True)
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = CompanyData(PROJECT, RUN / "inputs_final")
    results = diagnose(data)
    (HERE / "forecast_review.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
