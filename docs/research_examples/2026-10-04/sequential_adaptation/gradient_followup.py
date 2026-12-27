"""Exploratory training-gradient calibration; retains original fixed-weight study."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch.nn import functional as F

import run_study as s

ARMS = ["gru_ema", "gru_fixed", "attention_ema", "attention_fixed"]


def losses(model, teacher, batch, objective, detach=False):
    mean, scale, z = s.prediction(model, batch["x"], batch["u"])
    proper = s.nll_t(mean[:, 8:], scale[:, 8:], batch["y"][:, 8:]).mean()
    state = z[:, s.P["origins"]]
    online = state.detach() if detach else state
    if objective == "fixed":
        auxiliary = F.mse_loss(model.fixed_head(online), batch["fixed"])
    else:
        packet = torch.stack([batch["x"][:, i+1:i+9] for i in s.P["origins"]], 1).clone()
        packet[..., 2] = 0
        with torch.no_grad():
            target = teacher(packet.flatten(0, 1))[:, -1].reshape_as(state)
        auxiliary = F.mse_loss(model.auxiliary(online), target)
    spread = (state.flatten(0,1).var(0,unbiased=False)+1e-4).sqrt()
    variance = F.relu(s.P["variance_floor"]-spread).mean()
    return proper, auxiliary, variance


def measure(model, teacher, arrays, objective, seed):
    generator = torch.Generator().manual_seed(seed+789)
    parameters = list(model.encoder.parameters())
    ratios=[]
    for _ in range(8):
        ix=torch.randint(len(arrays["x"]),(64,),generator=generator)
        proper,auxiliary,_=losses(model,teacher,{k:v[ix] for k,v in arrays.items()},objective)
        gp=torch.cat([v.flatten() for v in torch.autograd.grad(proper,parameters,retain_graph=True)])
        ga=torch.cat([v.flatten() for v in torch.autograd.grad(auxiliary,parameters)])
        ratios.append(float(ga.norm()/gp.norm().clamp_min(1e-10)))
    return float(np.median(ratios))


def fit(seed, arm, arrays):
    kind, objective = arm.split("_")
    torch.manual_seed(seed)
    model=s.Model(kind)
    teacher=copy.deepcopy(model.encoder).requires_grad_(False)
    optimizer=torch.optim.Adam(model.parameters(),lr=s.P["learning_rate"])
    generator=torch.Generator().manual_seed(seed+13)
    weight=None
    before=None
    trace=[]
    began=time.perf_counter()
    for step in range(s.P["steps"]):
        if step==400:
            before=measure(model,teacher,arrays,objective,seed)
            weight=float(np.clip(.25/max(before,1e-8),1e-3,100))
        ix=torch.randint(len(arrays["x"]),(s.P["batch_size"],),generator=generator)
        proper,auxiliary,variance=losses(model,teacher,{k:v[ix] for k,v in arrays.items()},objective,detach=step<400)
        loss=proper+(.1 if step<400 else weight)*auxiliary+s.P["variance_weight"]*variance
        assert torch.isfinite(loss)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        optimizer.step()
        with torch.no_grad():
            for tp,op in zip(teacher.parameters(),model.encoder.parameters()):
                tp.lerp_(op,1-s.P["ema_decay"])
        if step%200==0 or step==s.P["steps"]-1:
            trace.append({"step":step+1,"nll":proper.item(),"auxiliary":auxiliary.item(),
                          "encoder_aux_weight":0 if step<400 else weight})
    after=measure(model,teacher,arrays,objective,seed)
    return model.eval(),teacher.eval(),trace,{"seconds":time.perf_counter()-began,"chosen_weight":weight,
                                            "unweighted_gradient_ratio_before":before,
                                            "weighted_gradient_ratio_before":weight*before,
                                            "weighted_gradient_ratio_after":weight*after}


def main():
    torch.set_num_threads(s.P["threads"])
    torch.use_deterministic_algorithms(True)
    parent=s.ROOT/"results"
    assert (parent/"target_diagnostics.json").exists()
    out=s.ROOT/"gradient_followup"
    out.mkdir(exist_ok=False)
    s.jsave(out/"protocol.json",{
        "status":"exploratory continuation after inspecting parent results and target diagnostics",
        "reason":"Endpoint weighted auxiliary encoder gradients were much smaller than forecast gradients, especially for GRU EMA; equal raw MSE weights do not imply equal learning influence across target scales.",
        "rule":"Same 1600 steps. First 400: encoder learns proper loss and common variance floor; auxiliary predictor learns detached state with weight .1. Before step 401, measure median auxiliary/proper encoder gradient norm on eight training-only batches. Fix lambda=clip(.25/ratio,.001,100) thereafter. No evaluation-based selection or later weight adaptation.",
        "arms":ARMS,"seeds":s.P["seeds"],
        "controls":"Both learned EMA and fixed observable response targets, each on GRU and causal attention. Parent direct arms remain matched information/step baselines. All heads receive the same 600-step repair. Different auxiliary warmup/update schedule and extra gradient-calibration compute are explicit changes; no direct reproduction of a published balancing algorithm is claimed.",
        "scope":"Same inspected synthetic test worlds; exploratory evidence only. No new financial result and no guarantee that chosen ratios persist through training.",
        "source_sha256":s.sha(__file__),"parent_protocol_sha256":s.sha(s.ROOT/"protocol.json")})
    rows=[]
    runs=[]
    for seed in s.P["seeds"]:
        saved=torch.load(parent/f"{seed}_adaptive_direct.pt",weights_only=False,map_location="cpu")
        norm,tn=saved["normalizer"],saved["target_normalizer"]
        arrays,_=s.prepare(s.generate(seed+10000,s.P["train_episodes"],"train"),norm,tn)
        tests={w:s.generate(seed+20000,s.P["test_episodes"],w) for w in s.WORLDS}
        test_arrays={w:s.prepare(d,norm,tn)[0] for w,d in tests.items()}
        for arm in ARMS:
            model,teacher,trace,stats=fit(seed,arm,arrays)
            repaired,repair_seconds=s.repair(seed,model,arrays,s.P["repair_steps"])
            checkpoint=out/f"{seed}_{arm}.pt"
            torch.save({"seed":seed,"arm":arm,"kind":arm.split("_")[0],"model":model.state_dict(),
                        "teacher":teacher.state_dict(),"repaired_head":repaired.state_dict(),
                        "normalizer":norm,"target_normalizer":tn,"calibration":stats,
                        "source_sha256":s.sha(__file__)},checkpoint)
            copy_saved=torch.load(checkpoint,weights_only=False,map_location="cpu")
            replay=s.Model(copy_saved["kind"]).eval()
            replay.load_state_dict(copy_saved["model"])
            replay_head=s.new_head().eval()
            replay_head.load_state_dict(copy_saved["repaired_head"])
            forecasts={}
            max_error=0.0
            for label,head,rhead in [("native",None,None),("repaired",repaired,replay_head)]:
                for world,data in tests.items():
                    result=s.evaluate(model,head,test_arrays[world])
                    again=s.evaluate(replay,rhead,test_arrays[world])
                    max_error=max(max_error,max(float(np.max(np.abs(result[k]-again[k]))) for k in result))
                    assert max_error<1e-8
                    forecasts[(label,world)]=result
                    rows.extend(s.metric_rows(seed,arm,label,world,result,data))
            s.save_forecasts(out/f"{seed}_{arm}_forecasts.npz",forecasts)
            s.jsave(out/f"{seed}_{arm}_trace.json",trace)
            runs.append({"seed":seed,"arm":arm,**stats,"repair_seconds":repair_seconds,"max_replay_error":max_error,
                         "checkpoint_sha256":s.sha(checkpoint)})
            s.rowsave(out/"scores.csv",rows)
            s.rowsave(out/"runtime.csv",runs)
            print({"seed":seed,"arm":arm,"weight":stats["chosen_weight"],
                   "gradient_ratio_end":stats["weighted_gradient_ratio_after"]},flush=True)
    s.jsave(out/"verification.json",{"parent_fits":len(runs),"head_repairs":len(runs),
                                      "max_replay_error":max(r["max_replay_error"] for r in runs),
                                      "source_sha256":s.sha(__file__)})


if __name__=="__main__":
    main()
