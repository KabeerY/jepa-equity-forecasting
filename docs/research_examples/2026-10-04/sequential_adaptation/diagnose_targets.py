"""Post-fit target diagnostics. No neural weights or experiment results are changed."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

import run_study as s


def probe(train_x, train_y, test_x, test_y):
    a = np.column_stack([np.ones(len(train_x)), train_x])
    b = np.column_stack([np.ones(len(test_x)), test_x])
    coefficient = np.linalg.solve(a.T@a+1e-3*np.eye(a.shape[1]), a.T@train_y)
    error = ((b@coefficient-test_y)**2).mean(0)
    baseline = ((test_y-train_y.mean(0))**2).mean(0)
    return float(np.mean(1-error/np.maximum(baseline,1e-8)))


def target_data(model, teacher, arrays, arm):
    z = model.encoder(arrays["x"])[:, s.P["origins"]]
    if arm == "adaptive_fixed":
        return z, model.fixed_head(z), arrays["fixed"]
    packet = torch.stack([arrays["x"][:, i+1:i+9] for i in s.P["origins"]], 1)
    if "response_ema" in arm:
        packet = packet.clone()
        packet[..., 2] = 0
    with torch.no_grad():
        target = teacher(packet.flatten(0,1))[:, -1].reshape_as(z)
    return z, model.auxiliary(z), target


def main():
    torch.set_num_threads(s.P["threads"])
    torch.use_deterministic_algorithms(True)
    out = s.ROOT/"results"
    assert (out/"completion.json").exists()
    rows = []
    for seed in s.P["seeds"]:
        training_probe = s.generate(seed+31000, 512, "train")
        testing_probe = s.generate(seed+32000, 512, "train")
        for arm in s.P["arms"]:
            saved = torch.load(out/f"{seed}_{arm}.pt",weights_only=False,map_location="cpu")
            model = s.Model(saved["kind"]).eval()
            model.load_state_dict(saved["model"])
            train, _ = s.prepare(training_probe,saved["normalizer"],saved["target_normalizer"])
            test, _ = s.prepare(testing_probe,saved["normalizer"],saved["target_normalizer"])
            with torch.no_grad():
                ztrain = model.encoder(train["x"])[:,s.P["origins"]].flatten(0,1).numpy()
                ztest = model.encoder(test["x"])[:,s.P["origins"]].flatten(0,1).numpy()
            row = {"seed":seed,"arm":arm,
                   "state_response_probe_r2":probe(ztrain, training_probe["theta"][:,s.P["origins"]].reshape(-1,3),
                                                    ztest, testing_probe["theta"][:,s.P["origins"]].reshape(-1,3)),
                   "state_nuisance_probe_r2":probe(ztrain, training_probe["tokens"][:,s.P["origins"],2].reshape(-1,1),
                                                    ztest, testing_probe["tokens"][:,s.P["origins"],2].reshape(-1,1))}
            if arm.endswith("ema") or arm == "adaptive_fixed":
                teacher = s.Encoder(saved["kind"]).eval().requires_grad_(False)
                teacher.load_state_dict(saved["teacher"])
                with torch.no_grad():
                    _, _, target_train = target_data(model,teacher,train,arm)
                    _, pred, target = target_data(model,teacher,test,arm)
                    baseline = ((target-target_train.mean((0,1)))**2).mean().item()
                    error = ((target-pred)**2).mean().item()
                row["future_target_prediction_r2"] = 1-error/max(baseline,1e-8)
                row["target_mean_square_error"] = error
                ratios, cosines = [], []
                parameters = list(model.encoder.parameters())
                for k in range(8):
                    batch = {name:value[k*64:(k+1)*64] for name,value in train.items()}
                    mean,scale,_ = s.prediction(model,batch["x"],batch["u"])
                    proper = s.nll_t(mean[:,8:],scale[:,8:],batch["y"][:,8:]).mean()
                    _, pred, target = target_data(model,teacher,batch,arm)
                    auxiliary = F.mse_loss(pred,target)
                    gp = torch.cat([v.flatten() for v in torch.autograd.grad(proper,parameters)])
                    ga = torch.cat([v.flatten() for v in torch.autograd.grad(auxiliary,parameters)])
                    ratios.append(float(s.P["auxiliary_weight"]*ga.norm()/gp.norm().clamp_min(1e-10)))
                    cosines.append(float(torch.dot(gp,ga)/(gp.norm()*ga.norm()).clamp_min(1e-10)))
                row["weighted_aux_to_proper_gradient_norm_mean"] = float(np.mean(ratios))
                row["gradient_cosine_mean"] = float(np.mean(cosines))
            rows.append(row)
    s.jsave(out/"target_diagnostics.json",{
        "status":"post-fit exploratory diagnostic, no model selection or neural update",
        "source_sha256":s.sha(__file__),
        "scope":"Fresh synthetic train-law episodes; hidden response coefficients fit only separate diagnostic linear probes, never the representation or its deployed head. Probe accuracy is not sufficiency. Gradient ratios are local endpoint diagnostics, not a causal attribution experiment.",
        "rows":rows})
    print("Saved target diagnostics for",len(rows),"models",flush=True)


if __name__=="__main__":
    main()
