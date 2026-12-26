"""Exact constructed linear systems, not fitted financial models.

Illustrate transient growth despite stable eigenvalues, and why financial
gain should be measured through fixed observable input/output maps rather
than arbitrary latent-coordinate norms. These are established mathematical
properties; this example is not a novelty or empirical finance claim.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent


def main():
    stable = np.eye(2) * 0.8
    coupled = np.array([[0.8, 4.0], [0.0, 0.8]])
    impulse = np.array([0.0, 1.0])
    steps = np.arange(31)
    stable_path = np.stack([np.linalg.matrix_power(stable, int(h)) @ impulse for h in steps])
    coupled_path = np.stack([np.linalg.matrix_power(coupled, int(h)) @ impulse for h in steps])
    observed_peak = float(np.max(np.linalg.norm(coupled_path, axis=1)))
    scales = np.logspace(-3, 3, 61)
    latent_peaks, observable_peaks = [], []
    max_equivalence_error = 0.0
    for scale in scales:
        transform = np.diag([scale, 1.0])
        inverse = np.linalg.inv(transform)
        a_new = transform @ coupled @ inverse
        b_new = transform @ impulse
        c_new = inverse
        latent_path = np.stack([np.linalg.matrix_power(a_new, int(h)) @ b_new for h in steps])
        output_path = latent_path @ c_new.T
        max_equivalence_error = max(max_equivalence_error, float(np.max(np.abs(output_path - coupled_path))))
        assert np.allclose(output_path, coupled_path, atol=1e-10, rtol=1e-10)
        assert np.all(np.abs(np.linalg.eigvals(a_new)) < 1)
        latent_peaks.append(float(np.max(np.linalg.norm(latent_path, axis=1))))
        observable_peaks.append(float(np.max(np.linalg.norm(output_path, axis=1))))
    assert observed_peak > 8
    result = {
        "evidence_type": "exact_constructed_linear_system_not_financial_evidence",
        "A_uncoupled": stable.tolist(), "A_coupled": coupled.tolist(),
        "initial_state_equivalent_to_unit_impulse": impulse.tolist(),
        "eigenvalues_both_systems": np.linalg.eigvals(coupled).tolist(),
        "initial_observable_norm": float(np.linalg.norm(impulse)),
        "peak_observable_norm": observed_peak,
        "peak_step": int(np.argmax(np.linalg.norm(coupled_path, axis=1))),
        "scale_range": [float(scales[0]), float(scales[-1])],
        "latent_peak_range_under_equivalent_coordinates": [min(latent_peaks), max(latent_peaks)],
        "observable_peak_range_under_equivalent_coordinates": [min(observable_peaks), max(observable_peaks)],
        "max_input_output_equivalence_error": max_equivalence_error,
        "steps": steps.tolist(),
        "uncoupled_observable_norm": np.linalg.norm(stable_path, axis=1).tolist(),
        "coupled_observable_norm": np.linalg.norm(coupled_path, axis=1).tolist(),
    }
    (HERE / "observable_amplification.json").write_text(json.dumps(result, indent=2) + "\n")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))
    axes[0].plot(steps, np.linalg.norm(stable_path, axis=1), color="#727a8b", lw=2.5, label="Uncoupled")
    axes[0].plot(steps, np.linalg.norm(coupled_path, axis=1), color="#236baf", lw=2.5, label="Directed coupling")
    axes[0].set(xlabel="Steps after the same unit impulse", ylabel="Magnitude in fixed observable units", title="Same stable eigenvalues; different transient response")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.15)
    axes[1].loglog(scales, latent_peaks, color="#bf6240", lw=2.5, label="Peak latent-coordinate norm")
    axes[1].loglog(scales, observable_peaks, color="#236baf", lw=2.5, label="Peak observable norm")
    axes[1].set(xlabel="Rescaling of one latent coordinate", ylabel="Peak magnitude", title="Same system; different latent units")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.15, which="both")
    fig.text(0.5, 0.015, "Constructed example. No financial data, model fitting, or new theorem.", ha="center", fontsize=10, color="#596270")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(HERE / "observable_amplification.png", dpi=180)
    fig.savefig(HERE / "observable_amplification.pdf")
    print(json.dumps({k:v for k,v in result.items() if not isinstance(v,list) or len(v)<4},indent=2))


if __name__ == "__main__":
    main()
