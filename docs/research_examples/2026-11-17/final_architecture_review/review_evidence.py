"""Independent reductions of frozen Phase-1 evidence; no model or outcome fitting.

Run with --write once to create this review's JSON, or --verify to replay it.
The original source, models, manifests and score files are read-only inputs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "artifacts/research/worldline_final_2026-11-16_v1"
OUTPUT = Path(__file__).with_name("review_evidence.json")
HASHES = {}


def read(path):
    data = path.read_bytes()
    HASHES[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def evidence():
    record = read(RUN / "PHASE1_SELECTION_RECORD.json")
    selection = record["selection"]
    candidates = selection["serving_candidates"]
    minimum = min(x["validation_serving_score"] for x in candidates)
    tied = [x for x in candidates if x["validation_serving_score"] <= minimum * 1.005]
    practical = min(tied, key=lambda x: x["complexity"])
    assert practical["name"] == selection["practical_reference"]["name"]
    assert minimum == selection["best_validation_serving_score"]

    ledger = read(RUN / "parent_ledger.json")["parents"]
    statuses = {name: read(RUN / "parents" / name / "status.json") for name in ledger}
    research = selection["JEPA_research"]
    parent = research["representative_parent"]
    chosen = statuses[parent]
    family = [
        s
        for s in statuses.values()
        if s["identity"]["objective"] == research["objective"]
        and s["identity"]["view"] == research["view"]
        and s["identity"]["spec"] == chosen["identity"]["spec"]
    ]
    # Actual representative selection minimizes the declared 2019 score,
    # breaking exact ties by the fixed seed order.
    picked = min(
        family, key=lambda s: (s["best"]["response_score"], s["identity"]["seed"])
    )
    assert picked["name"] == parent

    profiles = read(RUN / "F0/PASS.json")
    source = read(
        ROOT / "artifacts/research/worldline_final_source_2026-11-16_v1/manifest.json"
    )
    threshold_record = read(RUN / "M6/thresholds.json")
    thresholds = threshold_record["thresholds"]
    calibration = []
    for path in sorted((RUN / "M6/calibration").glob("*.json")):
        values = read(path)
        world, seed_index = path.stem.rsplit("_", 1)
        calibration.append((world, int(seed_index), values))
    assert len(calibration) == 512
    for method, expected in thresholds.items():
        actual = np.maximum(
            np.quantile([x[2][method] for x in calibration], 0.975, axis=0),
            [0.01, 0.01],
        )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    per_world = defaultdict(list)
    for world, _, values in calibration:
        per_world[world].append(values["MARKET_JEPA"])
    largest = sorted(calibration, key=lambda x: x[2]["MARKET_JEPA"][0], reverse=True)[
        :13
    ]

    m6 = read(RUN / "M6/results.json")
    selected_scores = {}
    score_names = [parent + "_native_response", "PCA_RIDGE_2", "ZERO_LOG_EWMA"]
    for name in score_names:
        score = read(RUN / "scores" / name / "complete.json")
        selected_scores[name] = {
            "scope": "2023-August 2026, already-inspected fit-issuer development cohort",
            "calibrator": score["calibrator"],
            "fit_issuer_scores": score["roles"]["fit"],
        }

    # Analytic checks concern measurement, not a newly qualified detector.
    rho = 0.9
    covariance = np.array([[1, rho, 0], [rho, 1, 0], [0, 0, 1]])
    min_eigenvalue = float(np.linalg.eigvalsh(covariance).min())
    assert math.isclose(min_eigenvalue, 0.1, abs_tol=1e-12)
    oracle_examples = []
    for beta in ([1.0, 1.0, 0.0], [1.0, -1.0, 0.0]):
        b = np.array(beta)
        total = float(b @ covariance @ b + 1)
        diagonal = float(np.sum(b * b * np.diag(covariance)))
        oracle_examples.append(
            {
                "beta": beta,
                "true_residual_variance": 1.0,
                "true_total_variance": total,
                "diagonal_subtraction_residual_variance": total - diagonal,
                "full_covariance_subtraction_residual_variance": float(
                    total - b @ covariance @ b
                ),
            }
        )
    # A fresh numerical illustration of the population-boundary issue.
    rng = np.random.default_rng(20261117)
    draws = rng.normal(size=(2048, 126, 3)) @ np.linalg.cholesky(covariance).T
    centered = draws - draws.mean(axis=1, keepdims=True)
    sample_cov = np.einsum("nki,nkj->nij", centered, centered) / 125
    sample_min = np.linalg.eigvalsh(sample_cov)[:, 0]
    result = {
        "review_date": "2026-11-17",
        "scope": "Independent saved-record reductions plus analytic and fresh covariance-only checks",
        "new_optimizer_updates": 0,
        "original_packages_modified": False,
        "selection": {
            "practical_reference_reproduced": practical["name"],
            "practical_validation_score": practical["validation_serving_score"],
            "minimum_validation_score": minimum,
            "relative_tie": 0.005,
            "research_representative_reproduced": parent,
            "research_spec": chosen["identity"],
            "research_best": chosen["best"],
            "research_auxiliary_coefficient": chosen["coefficient"],
            "main_parent_count": len(statuses),
            "response_checkpoint_pass_counts": dict(
                sorted(
                    Counter(
                        s["best"]["response_score_pass"] for s in statuses.values()
                    ).items()
                )
            ),
            "serving_checkpoint_pass_counts": dict(
                sorted(
                    Counter(
                        s["best"]["serving_score_pass"] for s in statuses.values()
                    ).items()
                )
            ),
            "selected_learning_curve": [
                {
                    "pass": c["pass_number"],
                    "training_observable": c["fit_step_mean"]["observable"],
                    "validation_response_composite": c["response_score"],
                    "validation_forecast": c["serving_score"],
                    "pass_seconds": c["pass_seconds"],
                }
                for c in chosen["curves"]
            ],
        },
        "qualified_profile": {k: profiles[k] for k in ("cpu_profile", "mps_profile")},
        "admitted_R": {
            "dimensions": source["R_dimensions"],
            "filing_memory": source["R_filing_memory"],
            "stock": source["stock_fields"][:12],
            "context": source["context_fields"][:8],
            "facts": source["fact_fields"][:8],
            "source_use": source["source_use"],
        },
        "selected_scorecards": selected_scores,
        "M6": {
            "thresholds_reproduced": thresholds,
            "risk_threshold_equivalent_relative_scale_ratio": math.exp(
                thresholds["MARKET_JEPA"][1]
            ),
            "planted_risk_scale_ratio": 2,
            "top_13_mean_calibration_worlds": dict(Counter(x[0] for x in largest)),
            "neural_calibration_by_world": {
                w: {
                    "mean_median": float(np.median(a, axis=0)[0]),
                    "mean_q975": float(np.quantile(a, 0.975, axis=0)[0]),
                    "risk_median": float(np.median(a, axis=0)[1]),
                    "risk_q975": float(np.quantile(a, 0.975, axis=0)[1]),
                }
                for w, a in sorted(per_world.items())
            },
            "frozen_test_worlds": m6["summary"],
            "frozen_qualification": m6["qualification"],
            "observed_correlation_population_min_eigenvalue": min_eigenvalue,
            "existing_excitation_threshold": 0.1,
            "fresh_pure_post_shift_covariance_check": {
                "seed": 20261117,
                "draws": 2048,
                "observations_per_draw": 126,
                "fraction_sample_eigenvalue_at_least_point1": float(
                    np.mean(sample_min >= 0.1)
                ),
                "not_the_old_mixed_pre_post_monitoring_support_rate": True,
            },
            "oracle_residual_counterexamples_standardized_units": oracle_examples,
            "illustrative_mean_shift_not_a_replay": {
                "slope_shift": 0.45,
                "driver_std": 0.01,
                "noise_std": 0.012,
                "fully_adapted_normalized_effect": 0.45 * 0.01 / 0.012,
                "252_window_expected_fraction_replaced_in_90": 90 / 252,
                "idealized_90_day_normalized_effect": 0.45 * 0.01 / 0.012 * 90 / 252,
                "existing_rolling_threshold": thresholds["rolling"][0],
            },
        },
        "verification_scope": {
            "phase1_postrun_verifier_rerun": "3241 files verified; 1277 duplicate CPU/MPS case records agreed; log-only append documented",
            "fresh_neural_prediction_replay_in_this_review": False,
            "review_reads_Sols_fresh_12_request_replay": True,
            "new_detector_implemented_or_qualified": False,
        },
        "input_sha256": dict(sorted(HASHES.items())),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    value = evidence()
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.write:
        if OUTPUT.exists():
            raise SystemExit("Review already exists; use --verify or a new namespace.")
        OUTPUT.write_text(text)
    else:
        assert json.loads(OUTPUT.read_text()) == json.loads(text)
    print(
        json.dumps(
            {
                "status": "written" if args.write else "verified",
                "input_files": len(HASHES),
                "new_optimizer_updates": 0,
                "selected_research": value["selection"][
                    "research_representative_reproduced"
                ],
                "practical_reference": value["selection"][
                    "practical_reference_reproduced"
                ],
            }
        )
    )
