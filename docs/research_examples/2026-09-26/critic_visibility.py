"""Exact finite example: identical forecasts can need different repairs.

All probabilities are stipulated, and all Brier/TV calculations use rational
arithmetic. This is a constructed illustration, not fitted financial evidence.
"""

from fractions import Fraction as F
import hashlib
import json
from math import log
from pathlib import Path


HERE = Path(__file__).resolve().parent
P_S = {0: F(1, 2), 1: F(1, 2)}
P_Y1 = {0: F(1, 10), 1: F(9, 10)}
JOINT = {(s, y): P_S[s] * (P_Y1[s] if y else 1 - P_Y1[s])
         for s in [0, 1] for y in [0, 1]}


def total_variation(p, q):
    return sum(abs(p.get(k, F(0)) - q.get(k, F(0))) for k in p.keys() | q.keys()) / 2


def project_joint(joint, state):
    out = {}
    for (s, y), mass in joint.items():
        key = (state[s], y)
        out[key] = out.get(key, F(0)) + mass
    return out


def json_fraction(x):
    if isinstance(x, F):
        return {"exact": str(x), "value": float(x)}
    raise TypeError(type(x))


def evaluate(state):
    mass_z = {z: sum(P_S[s] for s in P_S if state[s] == z) for z in set(state.values())}
    p_z = {z: sum(P_S[s] * P_Y1[s] for s in P_S if state[s] == z) / mass_z[z] for z in mass_z}
    base = {s: F(1, 2) for s in P_S}
    repaired = {s: p_z[state[s]] for s in P_S}
    risk = lambda pred: sum(mass * (pred[s] - y) ** 2 for (s, y), mass in JOINT.items())
    fake_joint = lambda pred: {(s, y): P_S[s] * (pred[s] if y else 1 - pred[s]) for s in P_S for y in [0, 1]}
    head_error = sum(P_S[s] * (base[s] - repaired[s]) ** 2 for s in P_S)
    omitted_information = sum(P_S[s] * (P_Y1[s] - repaired[s]) ** 2 for s in P_S)
    assert risk(base) - risk(P_Y1) == head_error + omitted_information
    assert risk(repaired) - risk(P_Y1) == omitted_information
    state_tv = total_variation(project_joint(JOINT, state), project_joint(fake_joint(base), state))
    history_tv = total_variation(JOINT, fake_joint(base))
    repaired_history_tv = total_variation(JOINT, fake_joint(repaired))
    return {
        "state_mapping": state,
        "base_forecast_y1": F(1, 2),
        "base_brier_risk": risk(base),
        "best_state_only_brier_risk": risk(repaired),
        "best_full_history_brier_risk": risk(P_Y1),
        "decoder_error": head_error,
        "omitted_information_error": omitted_information,
        "real_vs_generated_tv_seen_by_state_critic": state_tv,
        "real_vs_generated_tv_seen_by_history_critic": history_tv,
        "tv_after_best_state_only_repair_seen_by_history_critic": repaired_history_tv,
        "balanced_optimal_state_critic_accuracy": (1 + state_tv) / 2,
        "balanced_optimal_history_critic_accuracy": (1 + history_tv) / 2,
    }


def main():
    assert sum(JOINT.values()) == 1
    assert sum(p for (s, y), p in JOINT.items() if y == 1) == F(1, 2)
    retained = evaluate({0: 0, 1: 1})
    discarded = evaluate({0: 0, 1: 0})
    assert retained["base_brier_risk"] == discarded["base_brier_risk"] == F(1, 4)
    assert retained["decoder_error"] == discarded["omitted_information_error"] == F(4, 25)
    assert discarded["decoder_error"] == retained["omitted_information_error"] == 0
    assert discarded["real_vs_generated_tv_seen_by_state_critic"] == 0
    assert discarded["real_vs_generated_tv_seen_by_history_critic"] == F(2, 5)
    entropy = lambda p: -p * log(p) - (1 - p) * log(1 - p)
    report = {
        "checked_date": "2026-09-26",
        "evidence_type": "exact_constructed_probability_example_not_financial_data",
        "setup": "A pre-cutoff observed bit S is equally likely 0 or 1. P(Y=1|S=0)=0.1 and P(Y=1|S=1)=0.9. Both initial models predict probability 0.5.",
        "retained_context_bad_head": retained,
        "discarded_context_optimal_head": discarded,
        "log_score_check_nats": {"base_risk": entropy(.5), "full_history_bayes_risk": entropy(.1),
                                 "information_cost_of_discarding_s": entropy(.5) - entropy(.1)},
        "checks": {"rational_score_decompositions": "passed", "rational_distribution_projection_checks": "passed",
                   "both_forecasts_calibrated_given_issued_probability": True,
                   "only_discarded_state_forecast_calibrated_given_entire_state": True},
        "limitations": ["These probabilities are stipulated, not estimated from markets.",
                        "A finite learned audit cannot attain an unrestricted optimal discriminator by assumption.",
                        "A failed finite audit does not prove state sufficiency; later regimes and other queries can differ.",
                        "The score decomposition and calibration distinction are established mathematics, not a new theorem."],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (HERE / "critic_visibility.json").write_text(json.dumps(report, indent=2, default=json_fraction) + "\n")
    print(json.dumps(report, indent=2, default=json_fraction))


if __name__ == "__main__":
    main()
