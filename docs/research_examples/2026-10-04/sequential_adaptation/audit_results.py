"""Replay every sequential study checkpoint and saved score; create analysis artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import run_study as s


def read_rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def keyed(rows):
    return {(int(r["seed"]), r["arm"], r["head"], r["world"], r["phase"]): r for r in rows}


def summarize(out, rows):
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in ["arm", "head", "world", "phase"])
        grouped.setdefault(key, []).append(row)
    summary = []
    for key, group in sorted(grouped.items()):
        row = dict(zip(["arm", "head", "world", "phase"], key))
        row["seeds"] = len(group)
        for metric in ["nll", "mse", "coverage", "width", "oracle_mean_mse"]:
            values = np.array([float(r[metric]) for r in group])
            row[metric] = float(values.mean())
            row[metric+"_seed_sd"] = float(values.std(ddof=1)) if len(values)>1 else 0.0
        summary.append(row)
    s.rowsave(out/"summary.csv", summary)
    return summary


def differences(out, seeds):
    comparisons = [
        ("adaptive_response_ema", "adaptive_direct"),
        ("adaptive_ema", "adaptive_direct"),
        ("adaptive_fixed", "adaptive_direct"),
        ("adaptive_direct", "static_direct"),
        ("attention_response_ema", "attention_direct"),
        ("attention_direct", "adaptive_direct"),
        ("prefix_direct", "adaptive_direct"),
    ]
    rows = []
    rng = np.random.default_rng(678909)
    for candidate, reference in comparisons:
        store = {(seed, arm): np.load(out/f"{seed}_{arm}_forecasts.npz")
                 for seed in seeds for arm in [candidate, reference]}
        for head in ["native", "repaired"]:
            for world in ["primary_adaptation"]+s.WORLDS:
                worlds = ["abrupt", "gradual", "reversal"] if world == "primary_adaptation" else [world]
                by_seed = []
                for seed in seeds:
                    a, b = store[seed, candidate], store[seed, reference]
                    # Preserve pairing of random episodes across worlds before resampling.
                    diff = np.mean([a[f"{head}__{w}__nll"][:, s.P["burn_in"]:]
                                    - b[f"{head}__{w}__nll"][:, s.P["burn_in"]:] for w in worlds], axis=(0, 2))
                    by_seed.append(diff)
                by_seed = np.stack(by_seed)
                boot = np.zeros(1500)
                for block in by_seed:
                    boot += block[rng.integers(len(block), size=(1500, len(block)))].mean(1)/len(seeds)
                row = {"candidate": candidate, "reference": reference, "head": head, "world": world,
                       "mean_nll_difference": float(by_seed.mean()), "ci_low": float(np.quantile(boot, .025)),
                       "ci_high": float(np.quantile(boot, .975)),
                       "seed_differences": [float(v) for v in by_seed.mean(1)],
                       "interpretation": "negative favors candidate; episode bootstrap conditional on these fitted seeds"}
                rows.append(row)
        for f in store.values():
            f.close()
    s.jsave(out/"paired_differences.json", rows)
    return rows


def report(out, summary, diffs):
    values = {(r["arm"], r["head"], r["world"], r["phase"]): r for r in summary}
    worlds = ["stable", "abrupt", "gradual", "reversal", "fast_cycle", "news_shift", "noise_shift", "weak_excitation", "cubic_misspecification"]
    methods = s.P["baselines"]["variants"]+s.P["arms"]
    lines = ["# Sequential response adaptation: results", "", "Synthetic diagnostic only. Lower negative log score is better.",
             "All worlds are independent evaluation episodes; all declared arms/seeds are retained.", "",
             "## Native-head mean negative log score", "", "| Method | "+" | ".join(worlds)+" |",
             "|---|"+"---:|"*len(worlds)]
    for method in methods:
        head = "analytic" if method in s.P["baselines"]["variants"] else "native"
        lines.append("| "+method+" | "+" | ".join(f'{values[method,head,w,"all"]["nll"]:.5f}' for w in worlds)+" |")
    lines += ["", "## Primary and matched auxiliary differences", "",
              "Candidate minus reference; negative favors candidate. Intervals resample independent episodes",
              "within each fitted seed and retain time/world pairing. They condition on the five trained models;",
              "they are not financial event intervals or complete uncertainty over model training.", "",
              "| Candidate vs reference | Head | Mean difference | Conditional 95% interval | All seed differences |",
              "|---|---|---:|---|---|"]
    for r in diffs:
        if r["world"] == "primary_adaptation":
            lines.append(f'| {r["candidate"]} vs {r["reference"]} | {r["head"]} | {r["mean_nll_difference"]:.6f} | '
                         f'[{r["ci_low"]:.6f}, {r["ci_high"]:.6f}] | '+", ".join(f'{v:.5f}' for v in r["seed_differences"])+" |")
    lines += ["", "## Native-head 80% interval coverage", "",
              "| Method | "+" | ".join(worlds)+" |", "|---|"+"---:|"*len(worlds)]
    for method in methods:
        head = "analytic" if method in s.P["baselines"]["variants"] else "native"
        lines.append("| "+method+" | "+" | ".join(f'{100*values[method,head,w,"all"]["coverage"]:.1f}%' for w in worlds)+" |")
    lines += ["", "## Evidence boundary", "",
              "The input called news is a generated numerical U, not article text or a measured financial surprise.",
              "The generator and output heads share a known quadratic basis. Cubic misspecification is outside it.",
              "A recurrent state has 12 coordinates. Attention and prefix MLPs can revisit the full prefix; their",
              "12-coordinate readouts do not mean their complete memory is 12-dimensional. Parameter counts are saved.",
              "All adaptive objectives receive the same observations and response labels. Masking the teacher's",
              "nuisance channel uses a declared synthetic exclusion prior. No generator parameters supervise the learner.",
              "The BOCPD prior and reset law are disclosed and not true-parameter or future-change access.",
              "A matched replacement head is fitted for every state using adaptive training observations, including",
              "the state trained only on stable histories. Proper-loss training already anchors every representation.",
              "This is one fixed auxiliary weight, training budget, state width and conditional output family.",
              "Neither positive nor negative results establish a broad JEPA, foundation-model or financial claim.", ""]
    (out/"report.md").write_text("\n".join(lines))


def figures(out, seeds, diffs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (candidate, reference, title) in zip(axes, [
        ("adaptive_response_ema", "adaptive_direct", "Recurrent encoder: response EMA minus direct"),
        ("attention_response_ema", "attention_direct", "Causal attention: response EMA minus direct")]):
        for j, head in enumerate(["native", "repaired"]):
            rs = [r for r in diffs if r["candidate"] == candidate and r["reference"] == reference
                  and r["head"] == head and r["world"] in s.WORLDS]
            rs = sorted(rs, key=lambda r:s.WORLDS.index(r["world"]))
            x = np.arange(len(rs))+(j-.5)*.22
            y = np.array([r["mean_nll_difference"] for r in rs])
            low = np.array([r["ci_low"] for r in rs])
            high = np.array([r["ci_high"] for r in rs])
            ax.errorbar(x, y, yerr=np.maximum(0,np.stack([y-low,high-y])), fmt="o", ms=4,
                        capsize=2, label=head)
        ax.axhline(0, color="black", lw=.8)
        ax.set_xticks(np.arange(len(s.WORLDS)), [w.replace('_',' ') for w in s.WORLDS], rotation=60, ha="right")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("NLL difference (nats); negative favors EMA")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Synthetic sequential adaptation — episode intervals conditional on five fitted seeds", fontsize=11)
    fig.tight_layout()
    fig.savefig(out/"auxiliary_differences.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9,4.5))
    for arm, head in [("static_direct","native"),("adaptive_direct","native"),
                      ("adaptive_response_ema","native"),("attention_direct","native"),("bocpd","bocpd")]:
        curves=[]
        for seed in seeds:
            data=s.generate(seed+20000,s.P["test_episodes"],"abrupt")
            path=out/f"{seed}_baselines.npz" if arm=="bocpd" else out/f"{seed}_{arm}_forecasts.npz"
            with np.load(path) as saved:
                err=(saved[f"{head}__abrupt__mean"]-data["true_mean"])**2
                curves.append(err.mean(0))
        curve=np.mean(curves,0)
        ax.plot(np.arange(24,56)-32,curve[24:56],label=arm.replace('_',' '),lw=1.5)
    ax.axvline(0,color="black",ls="--",lw=.8)
    ax.set(xlabel="Observations since hidden response changed",ylabel="MSE against generator mean (diagnostic only)",
           title="Synthetic abrupt change: forecasting before assimilating the current response")
    ax.legend(frameon=False,fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"adaptation_profile.png",dpi=170)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    out=s.ROOT/("smoke_results" if args.smoke else "results")
    assert (out/"completion.json").exists(), "Refuse to audit an incomplete run"
    torch.set_num_threads(s.P["threads"])
    torch.use_deterministic_algorithms(True)
    manifest=json.loads((out/"manifest.json").read_text())
    assert manifest["source_sha256"]==s.sha(s.ROOT/"run_study.py")
    assert manifest["protocol_sha256"]==s.sha(s.ROOT/"protocol.json")
    rows=read_rows(out/"scores.csv")
    expected=keyed(rows)
    runtime=read_rows(out/"runtime.csv")
    assert len(expected)==len(rows)
    seeds=sorted({int(r["seed"]) for r in runtime})
    max_forecast_error=0.0
    max_score_error=0.0
    replayed=[]
    checked=set()
    for run in runtime:
        seed,arm=int(run["seed"]),run["arm"]
        stem=f"{seed}_{arm}"
        assert run["checkpoint_sha256"]==s.sha(out/f"{stem}.pt")
        saved=torch.load(out/f"{stem}.pt",weights_only=False,map_location="cpu")
        assert saved["source_sha256"]==manifest["source_sha256"]
        assert saved["protocol_sha256"]==manifest["protocol_sha256"]
        norm=s.normalizer(s.generate(seed+10000,saved["train_episodes"],"train"))
        assert all(np.array_equal(norm[k],saved["normalizer"][k]) for k in norm)
        model=s.Model(saved["kind"]).eval()
        model.load_state_dict(saved["model"])
        repaired=s.new_head().eval()
        repaired.load_state_dict(saved["repaired_head"])
        with np.load(out/f"{stem}_forecasts.npz") as forecasts:
            for world in s.WORLDS:
                data=s.generate(seed+20000,saved["test_episodes"],world)
                arrays,_=s.prepare(data,norm,saved["target_normalizer"])
                for label,head in [("native",None),("repaired",repaired)]:
                    result=s.evaluate(model,head,arrays)
                    for key,value in result.items():
                        error=float(np.max(np.abs(value-forecasts[f"{label}__{world}__{key}"])))
                        max_forecast_error=max(max_forecast_error,error)
                        assert error<1e-8,(stem,world,key,error)
                    for row in s.metric_rows(seed,arm,label,world,result,data):
                        key=(seed,arm,label,world,row["phase"])
                        checked.add(key)
                        for metric in ["nll","mse","coverage","width","oracle_mean_mse"]:
                            error=abs(float(expected[key][metric])-row[metric])
                            max_score_error=max(max_score_error,error)
                            assert error<1e-10,(key,metric,error)
        replayed.append({"seed":seed,"arm":arm,"checkpoint_sha256":run["checkpoint_sha256"],"replayed":True})
        print(f"Replayed {stem}",flush=True)
    count=24 if args.smoke else s.P["test_episodes"]
    for seed in seeds:
        with np.load(out/f"{seed}_baselines.npz") as forecasts:
            for mode in s.P["baselines"]["variants"]:
                for world in s.WORLDS:
                    data=s.generate(seed+20000,count,world)
                    result=s.bocpd(data) if mode=="bocpd" else s.regression(data,mode)
                    for key,value in result.items():
                        error=float(np.max(np.abs(value-forecasts[f"{mode}__{world}__{key}"])))
                        max_forecast_error=max(max_forecast_error,error)
                        assert error<1e-8,(mode,world,key,error)
                    for row in s.metric_rows(seed,mode,"analytic",world,result,data):
                        key=(seed,mode,"analytic",world,row["phase"])
                        checked.add(key)
                        for metric in ["nll","mse","coverage","width","oracle_mean_mse"]:
                            error=abs(float(expected[key][metric])-row[metric])
                            max_score_error=max(max_score_error,error)
                            assert error<1e-10
        print(f"Replayed analytic baselines for {seed}",flush=True)
    assert checked==set(expected)
    # Confirm matched initialization independently from the train-loop implementation.
    for kind in ["gru","attention"]:
        torch.manual_seed(921)
        a=s.Model(kind)
        torch.manual_seed(921)
        b=s.Model(kind)
        assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    s.rowsave(out/"checkpoint_audit.csv",replayed)
    summary=summarize(out,rows)
    diffs=differences(out,seeds)
    report(out,summary,diffs)
    if not args.smoke:
        figures(out,seeds,diffs)
    s.jsave(out/"verification.json",{"checkpoint_replays":len(replayed),"score_rows_checked":len(checked),
                                     "max_forecast_error":max_forecast_error,"max_score_error":max_score_error,
                                     "normalization_replayed":True,"matched_initialization_checked":True,
                                     "audit_source_sha256":s.sha(__file__),"baseline_replay":True})
    print(json.dumps(json.loads((out/"verification.json").read_text()),indent=2),flush=True)


if __name__=="__main__":
    main()
