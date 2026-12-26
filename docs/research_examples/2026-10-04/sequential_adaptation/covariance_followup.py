"""Exploratory matched covariance-head repair. All parent representations stay frozen."""
from __future__ import annotations

import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import run_study as s


def full_law(p, u):
    phi = torch.stack([torch.ones_like(u), u, (u*u-1)/np.sqrt(2)], -1)
    mean = (p[..., :3]*phi).sum(-1)
    q = p[..., 3:]
    # Cholesky covariance admits signed cross terms while remaining PSD.
    v0 = F.softplus(q[..., 0])*phi[..., 0]+q[..., 1]*phi[..., 1]+q[..., 3]*phi[..., 2]
    v1 = F.softplus(q[..., 2])*phi[..., 1]+q[..., 4]*phi[..., 2]
    v2 = F.softplus(q[..., 5])*phi[..., 2]
    return mean, (v0*v0+v1*v1+v2*v2+1e-4).sqrt()


def new_head(seed):
    torch.manual_seed(seed+500)
    head = nn.Sequential(nn.Linear(s.P["state_width"],32),nn.SiLU(),nn.Linear(32,9))
    with torch.no_grad():
        head[-1].weight[3:] *= .1
        head[-1].bias[3:] = torch.tensor([np.log(np.expm1(.55)),0,np.log(np.expm1(.15)),0,0,np.log(np.expm1(.15))])
    return head


def main():
    torch.set_num_threads(s.P["threads"])
    torch.use_deterministic_algorithms(True)
    parent=s.ROOT/"results"
    assert (parent/"completion.json").exists()
    out=s.ROOT/"covariance_head_followup"
    out.mkdir(exist_ok=False)
    # Freeze the scope before inspecting follow-up scores.
    s.jsave(out/"protocol.json",{
        "status":"exploratory post-parent-fit output-family diagnostic",
        "trigger":"Code review found the original diagonal response-basis variance excludes covariance cross terms admitted by Bayesian regression. Partial primary parent scores had been inspected; this is not preregistered confirmation.",
        "scope":"Freeze all 40 encoders; fit identical 12->32->9 Student-t(df=8) heads using full Cholesky response-basis covariance. Same training pairs, 600 steps, optimizer, learning rate and batch indices as original repair; head family gains 99 parameters. No generator labels.",
        "comparison":"Full covariance head minus original repaired diagonal head, paired on all original evaluation episodes. Neither head represents a full arbitrary mixture law.",
        "parent_protocol_sha256":s.sha(s.ROOT/"protocol.json"),
        "source_sha256":s.sha(__file__)})
    # The original diagonal scale family is contained exactly in this covariance family.
    torch.manual_seed(998)
    p=torch.randn(11,6,dtype=torch.float64)
    u=torch.linspace(-2,2,11,dtype=torch.float64)
    bigger=torch.zeros(11,9,dtype=torch.float64)
    bigger[:,:3]=p[:,:3]
    bigger[:,[3,5,8]]=torch.log(torch.expm1(torch.sqrt(F.softplus(p[:,3:]))))
    m0,s0=s.law(p,u)
    m1,s1=full_law(bigger,u)
    assert torch.max(torch.abs(m0-m1))<1e-12
    assert torch.max(torch.abs(s0-s1))<1e-12
    original_law=s.law
    rows=[]
    verification=[]
    for seed in s.P["seeds"]:
        for arm in s.P["arms"]:
            saved=torch.load(parent/f"{seed}_{arm}.pt",weights_only=False,map_location="cpu")
            model=s.Model(saved["kind"]).eval().requires_grad_(False)
            model.load_state_dict(saved["model"])
            arrays,_=s.prepare(s.generate(seed+10000,s.P["train_episodes"],"train"),saved["normalizer"],saved["target_normalizer"])
            cache=[]
            with torch.no_grad():
                for start in range(0,len(arrays["x"]),128):
                    cache.append(model.encoder(arrays["x"][start:start+128])[:,7:-1].reshape(-1,s.P["state_width"]))
            states=torch.cat(cache)
            u,y=(arrays[k][:,8:].flatten() for k in ["u","y"])
            head=new_head(seed)
            optimizer=torch.optim.Adam(head.parameters(),lr=s.P["learning_rate"])
            generator=torch.Generator().manual_seed(seed+501)
            for _ in range(s.P["repair_steps"]):
                ix=torch.randint(len(states),(s.P["repair_batch_size"],),generator=generator)
                mean,scale=full_law(head(states[ix]),u[ix])
                loss=s.nll_t(mean,scale,y[ix]).mean()
                assert torch.isfinite(loss)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(),5)
                optimizer.step()
            head.eval()
            checkpoint=out/f"{seed}_{arm}.pt"
            torch.save({"head":head.state_dict(),"parent_sha256":s.sha(parent/f"{seed}_{arm}.pt")},checkpoint)
            replay=new_head(seed).eval()
            replay.load_state_dict(torch.load(checkpoint,weights_only=True)["head"])
            forecasts={}
            max_error=0.0
            s.law=full_law
            for world in s.WORLDS:
                data=s.generate(seed+20000,s.P["test_episodes"],world)
                test,_=s.prepare(data,saved["normalizer"],saved["target_normalizer"])
                result=s.evaluate(model,head,test)
                again=s.evaluate(model,replay,test)
                max_error=max(max_error,max(float(np.max(np.abs(result[k]-again[k]))) for k in result))
                assert max_error<1e-8
                forecasts[("full_covariance",world)]=result
                rows.extend(s.metric_rows(seed,arm,"full_covariance",world,result,data))
            s.law=original_law
            s.save_forecasts(out/f"{seed}_{arm}_forecasts.npz",forecasts)
            verification.append({"seed":seed,"arm":arm,"max_replay_error":max_error,
                                 "head_parameters":sum(p.numel() for p in head.parameters()),
                                 "parent_sha256":s.sha(parent/f"{seed}_{arm}.pt")})
            s.rowsave(out/"scores.csv",rows)
            print("Covariance repair",seed,arm,flush=True)
    s.jsave(out/"verification.json",{"heads":len(verification),"replays":verification,
                                      "diagonal_family_containment_checked":True,
                                      "original_law_restored":s.law is original_law})
    # All differences retained, including worse heads and every test environment.
    import csv
    old=list(csv.DictReader((parent/"scores.csv").open()))
    reference={(int(r["seed"]),r["arm"],r["world"],r["phase"]):r for r in old if r["head"]=="repaired"}
    differences=[]
    for r in rows:
        old=reference[r["seed"],r["arm"],r["world"],r["phase"]]
        differences.append({"seed":r["seed"],"arm":r["arm"],"world":r["world"],"phase":r["phase"],
                            "nll_full_minus_diagonal":r["nll"]-float(old["nll"]),
                            "coverage_full":r["coverage"],"coverage_diagonal":float(old["coverage"])})
    s.rowsave(out/"differences.csv",differences)
    print(json.dumps({"heads":len(verification),"max_replay_error":max(v["max_replay_error"] for v in verification)}),flush=True)


if __name__=="__main__":
    main()
