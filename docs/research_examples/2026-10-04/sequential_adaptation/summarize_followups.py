"""Verify follow-up saved scores against forecasts and report all primary contrasts."""
from __future__ import annotations

import csv
import json

import numpy as np

import run_study as s


def read(path):
    return list(csv.DictReader(path.open()))


def audit(directory):
    assert (directory/"verification.json").exists()
    rows=read(directory/"scores.csv")
    index={(int(r["seed"]),r["arm"],r["head"],r["world"],r["phase"]):r for r in rows}
    checked=0
    largest=0.0
    for path in sorted(directory.glob('*_forecasts.npz')):
        seed_text,arm=path.stem.removesuffix('_forecasts').split('_',1)
        seed=int(seed_text)
        with np.load(path) as f:
            heads=sorted({k.split('__')[0] for k in f.files})
            for world in s.WORLDS:
                data=s.generate(seed+20000,s.P["test_episodes"],world)
                for head in heads:
                    result={k:f[f'{head}__{world}__{k}'] for k in ['mean','nll','lower','upper']}
                    for row in s.metric_rows(seed,arm,head,world,result,data):
                        key=seed,arm,head,world,row["phase"]
                        for metric in ['nll','mse','coverage','width','oracle_mean_mse']:
                            error=abs(row[metric]-float(index[key][metric]))
                            largest=max(largest,error)
                            assert error<1e-10
                        checked+=1
    assert checked==len(rows)==len(index)
    s.jsave(directory/'score_verification.json',{'score_rows':checked,'max_error':largest,'audit_source_sha256':s.sha(__file__)})
    return rows


def main():
    root=s.ROOT
    parent=read(root/'results/scores.csv')
    covariance=audit(root/'covariance_head_followup')
    gradient=audit(root/'gradient_followup')
    primary={'abrupt','gradual','reversal'}
    summaries=[]
    for study,rows in [('parent',parent),('covariance',covariance),('gradient',gradient)]:
        for arm,head in sorted({(r['arm'],r['head']) for r in rows}):
            per_seed=[]
            for seed in s.P['seeds']:
                a=[r for r in rows if int(r['seed'])==seed and r['arm']==arm and r['head']==head
                   and r['phase']=='all' and r['world'] in primary]
                assert len(a)==3
                per_seed.append(np.mean([float(r['nll']) for r in a]))
            summaries.append({'study':study,'arm':arm,'head':head,'nll':float(np.mean(per_seed)),
                              'seed_nll':list(map(float,per_seed))})
    s.jsave(root/'followup_summary.json',summaries)
    lookup={(r['study'],r['arm'],r['head']):r for r in summaries}
    comparisons=[]
    for arm,base in [('gru_ema','adaptive_direct'),('gru_fixed','adaptive_direct'),
                     ('attention_ema','attention_direct'),('attention_fixed','attention_direct')]:
        for head in ['native','repaired']:
            a=lookup['gradient',arm,head]
            b=lookup['parent',base,head]
            diff=np.array(a['seed_nll'])-np.array(b['seed_nll'])
            comparisons.append({'candidate':arm,'reference':base,'head':head,
                                'mean_nll_difference':float(diff.mean()),'seed_differences':list(map(float,diff))})
    s.jsave(root/'gradient_followup/primary_differences.json',comparisons)
    lines=['# Exploratory follow-ups','','Negative differences favor the follow-up. Same inspected synthetic evaluation worlds;',
           'these are not independent confirmatory experiments. Every arm and seed is retained.','',
           '## Training-gradient calibration','','| Candidate vs parent direct | Head | Primary NLL difference | Five seed differences |',
           '|---|---|---:|---|']
    for r in comparisons:
        lines.append(f"| {r['candidate']} vs {r['reference']} | {r['head']} | {r['mean_nll_difference']:.6f} | "+
                     ', '.join(f'{v:.5f}' for v in r['seed_differences'])+' |')
    lines+=['','## Full covariance repair','','| Encoder | Full covariance minus original repaired head |', '|---|---:|']
    for arm in s.P['arms']:
        a=lookup['covariance',arm,'full_covariance']
        b=lookup['parent',arm,'repaired']
        lines.append(f"| {arm} | {a['nll']-b['nll']:.6f} |")
    lines+=['','The output-family change adds covariance cross terms and 99 head parameters; encoders stay frozen.',
            'The gradient experiment changes auxiliary warmup and selects one weight from training-only gradients.',
            'The rule targets a 0.25 relative encoder-gradient norm at calibration; later ratios may differ.',
            'Both fixes are exploratory. Neither changes the original protocol, checkpoint or reported score.','']
    (root/'followup_report.md').write_text('\n'.join(lines))
    print(json.dumps(comparisons,indent=2))


if __name__=='__main__':
    main()
