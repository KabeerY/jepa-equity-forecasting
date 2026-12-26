"""Reproduce in-sample common-query and separate validation negative-control scores."""
from pathlib import Path
import sys
import csv
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'code'))
from research.portfolio_dependence.run import read,save,CONFIG,location,load_data,predict,losses

cfg=read(CONFIG);out=location(cfg);definition=read(out/'models/definition.json')
metrics={};daily=[]
for phase,fold in [('fit_common_ordinary_queries','train'),('validation_exam','validation')]:
    data=load_data(cfg,fold);p=predict(definition,data['features'])
    A=data['A'][:,0,0] if fold=='train' else data['A'][:,0]
    b=data['b'][:,0,0] if fold=='train' else data['b'][:,0]
    d=data['d'][:,0,0] if fold=='train' else data['d'][:,0]
    for group in ['ordinary','challenger','permuted']:
        scores=[]
        for seed in cfg['seeds']:
            values=losses(A,b,d,p[f'{group}_{seed}']);scores.append(values)
            daily.extend({'phase':phase,'date':date,'model':f'{group}_{seed}','tail_loss':float(value)} for date,value in zip(data['dates'],values))
        metrics[f'{phase}/{group}']=float(np.mean(scores))
save(out/'negative_control_summary.json',{'metrics':metrics,'fit_evaluation_is_in_sample':True,'fit_evaluation_queries':'same ordinary-budget portfolios for every arm',
     'rank_permutation':'within-date base scores before selecting additional eight; same budgets and seeds; no audit evaluation'})
with (out/'negative_control_daily.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(daily[0]));w.writeheader();w.writerows(daily)
