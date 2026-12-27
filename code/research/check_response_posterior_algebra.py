"""Constructed algebra check, not a financial experiment or new model fit.

Object: uncertainty in a persistent response coefficient. Controls: fixed
coefficient, shared posterior draw per path, and independent redraw per step.
Estimands: conditional variance, interval coverage, multi-step sum variance.
Kill checks: zero posterior variance recovers the fixed law; one-step marginal
agreement must not imply agreement of the path law. Stop after exact arithmetic.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sigma, beta_sd = 0.01, 0.5
    z = NormalDist().inv_cdf(0.9)
    rows = []
    for factor in (0.0, 0.02, 0.04):
        variance = sigma**2 + beta_sd**2 * factor**2
        coverage = math.erf((z * sigma / math.sqrt(variance)) / math.sqrt(2))
        rows.append(
            {
                "factor": factor,
                "conditional_variance": variance,
                "fixed_coefficient_nominal_80_actual_coverage": coverage,
            }
        )
    assert abs(rows[0]["fixed_coefficient_nominal_80_actual_coverage"] - 0.8) < 1e-12
    assert (
        rows[2]["conditional_variance"]
        > rows[1]["conditional_variance"]
        > rows[0]["conditional_variance"]
    )
    drift_sd = 0.002
    horizons = []
    for h in (1, 5, 20):
        shared = h * sigma**2 + h * h * drift_sd**2
        independent = h * (sigma**2 + drift_sd**2)
        fixed = h * sigma**2
        horizons.append(
            {
                "horizon": h,
                "shared_state_sum_variance": shared,
                "independently_redrawn_state_sum_variance": independent,
                "fixed_state_sum_variance": fixed,
            }
        )
        assert (h * sigma**2 + h * h * 0.0) == fixed
        if h == 1:
            assert shared == independent
        else:
            assert shared > independent > fixed
    result = {
        "status": "passed_exact_constructed_algebra",
        "financial_observations_used": 0,
        "optimizer_updates": 0,
        "beta_standard_deviation": beta_sd,
        "daily_noise_standard_deviation": sigma,
        "conditional_factor_checks": rows,
        "drift_standard_deviation": drift_sd,
        "path_coupling_checks": horizons,
        "interpretation": "Shows a representational-family distinction only; does not identify the cause of the financial model's errors or establish a financial gain",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
