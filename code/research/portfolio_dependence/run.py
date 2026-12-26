"""Run the locked US campaign: preflight -> development -> fit -> audit -> decision.

Never execute `audit` until model selection is frozen. The archive reader advances
sequentially; issue receipts are durable before a next-close outcome is opened.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS","1")
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(1)
from .core import *


def utc():return datetime.now(timezone.utc).isoformat()


def location(cfg):return ROOT/cfg['output']


def freeze(cfg):
    out=location(cfg);out.mkdir(parents=True,exist_ok=True)
    paths=[CONFIG,ROOT/cfg['brief'],ROOT/cfg['parent']]
    source=ROOT/cfg['source']
    paths.extend(source/n for n in ['source.json','manifest.json','QUALIFIED.json','close.npy','unsafe_transition.npy','context.npy'])
    paths.extend(sorted(Path(__file__).parent.glob('*.py')))
    paths.append(ROOT/'docs/proposals/2026-11-30-portfolio-dependence/IMPLEMENTATION_CONTRACT.md')
    record={'at':utc(),'config':cfg,'files':{str(p.relative_to(ROOT)):sha(p) for p in paths},
            'late_audit_outcomes_opened':False,'source_arrays_not_modified':True,
            'scope':'Run1 US fixed marginals; replication only on all three locked portable gates'}
    target=out/'DESIGN_FREEZE.json'
    if target.exists():
        old=read(target)
        assert old['files']==record['files'], 'Frozen design/code changed; version and record amendment before proceeding'
    else:save(target,record)
    return record


class Ranker:
    def __init__(self):self.x=[];self.y=[];self.years=[];self.year=None;self.center=None;self.scale=None;self.coef=None
    def fit(self,year):
        if self.year==year:return
        self.year=year
        use=[i for i,y in enumerate(self.years) if y<year]
        if not use:
            self.coef=None;return
        x=np.concatenate([self.x[i] for i in use]);y=np.concatenate([self.y[i] for i in use])
        weight=np.concatenate([np.full(len(self.y[i]),1/len(self.y[i])) for i in use]);weight/=weight.sum()
        self.center=weight@x;self.scale=np.maximum(np.sqrt(weight@((x-self.center)**2)),1e-8)
        z=(x-self.center)/self.scale
        target=y-weight@y
        self.coef=np.linalg.solve((z.T*weight)@z+np.eye(z.shape[1])*.01,z.T@(weight*target))
        self.intercept=float(weight@y)
    def predict(self,x):
        return np.zeros(len(x)) if self.coef is None else self.intercept+(x-self.center)/self.scale@self.coef
    def add(self,x,y,year):
        good=np.isfinite(y)
        if good.any():
            # Each complete training date gets the same total ranker weight.
            self.x.append(x[good]);self.y.append(y[good]);self.years.append(year)
    def record(self):
        return {'year':self.year,'prior_target_rows':sum(len(y) for y,yr in zip(self.y,self.years) if yr<self.year),
                'max_training_year':max([y for y in self.years if y<self.year],default=None),
                'center':None if self.center is None else self.center,'scale':None if self.scale is None else self.scale,
                'coefficients':self.coef,'intercept':getattr(self,'intercept',0.)}


def aggregate(A,b,d,good,ns):
    result=[]
    for ix in [np.arange(2*ns),np.arange(2*ns,len(d))]:
        use=ix[good[ix]]
        if not len(use):return None
        result.append((A[use].mean(0),b[use].mean(0),d[use].mean()))
    return np.stack([x[0] for x in result]),np.stack([x[1] for x in result]),np.array([x[2] for x in result])


def selection_indices(nbase,pred,date,cfg):
    random=rng(cfg['namespaces']['train'],date,'selection')
    order=random.permutation(nbase)
    shared=order[:8];remain=order[8:]
    ordinary=np.r_[shared,remain[:8]]
    scores=pred.reshape(nbase,2).max(1)
    challenger=np.r_[shared,remain[np.argsort(-scores[remain],kind='stable')[:8]]]
    perm=rng(cfg['namespaces']['permutation'],date).permutation(scores)
    permuted=np.r_[shared,remain[np.argsort(-perm[remain],kind='stable')[:8]]]
    baskets=2*nbase+random.choice(cfg['candidate_baskets'],8,replace=False)
    return [np.r_[np.column_stack([2*i,2*i+1]).ravel(),baskets] for i in [ordinary,challenger,permuted]]


def build(stage,cfg):
    out=location(cfg)
    freeze(cfg)
    if stage=='audit':
        assert (out/'MODEL_FREEZE.json').exists()
        model_freeze=read(out/'MODEL_FREEZE.json')
        assert model_freeze['design_sha256']==sha(out/'DESIGN_FREEZE.json')
        cap=cfg['audit_final_maturity']
        model_definition=read(out/'models/definition.json')
    else:cap='2020-12-31'
    a=Archive(cfg,cap=cap)
    ranker=Ranker();saved_years=set();seen={};counts={};started=time.time()
    # Resuming rebuilds deterministic history but never rewrites an existing receipt.
    for t,date0 in enumerate(a.dates):
        date=str(date0)
        if date>cap:break
        a.advance(t)
        year=int(date[:4])
        phase=None
        if stage=='development':
            if 2011<=year<=2018:phase='train';role='fit'
            elif year==2019:phase='validation';role='issuer_validation'
            elif year==2020:phase='diagnostic';role='issuer_validation'
        elif cfg['audit'][0]<=date<=cfg['audit'][1]:phase='audit';role='issuer_holdout'
        if phase is None:continue
        dest=out/'cache'/phase/date
        if (dest/'evaluated.npz').exists():
            if phase=='train':
                d=np.load(dest/'evaluated.npz')
                if bool(d['ranker_legal']):ranker.add(d['rankx'],d['ranktarget'],year)
            counts[phase]=counts.get(phase,0)+1
            continue
        try:p=panel(a,role)
        except ValueError as exc:
            save(out/'exclusions'/phase/(date+'.json'),{'date':date,'phase':phase,'reason':str(exc),'asof_eligible':len(a.ids(role))})
            continue
        w,hashes,ns=queries(p,date,phase,cfg)
        for h in hashes:
            # No signed holdings shared across phases, even across different dates.
            assert h not in seen or seen[h]==phase
            seen[h]=phase
        z=project(p,w)
        c=np.quantile(z[0],.1,axis=1)
        s=np.maximum(np.std(z[0],axis=1),cfg['vol_floor'])
        pred=np.zeros(2*ns)
        rx=np.zeros((2*ns,39))
        if phase=='train':
            ranker.fit(year)
            rx=ranker_features(p,w[:2*ns],z[:,:2*ns])
            pred=ranker.predict(rx)
            if year not in saved_years:
                save(out/'rankers'/f'{year}.json',ranker.record());saved_years.add(year)
            selected=selection_indices(ns,pred,date,cfg)
            chosen=np.unique(np.concatenate(selected))
        else:selected=[];chosen=np.arange(len(w))
        dest.mkdir(parents=True,exist_ok=True)
        path=dest/'forecast.npz'
        pairrng=rng(cfg['namespaces'][phase],date,'pairs')
        pairs=pairrng.choice(len(p['ids']),size=(cfg['exam_pairs'],2),replace=True)
        for pair in pairs:
            while pair[1]==pair[0]:pair[1]=pairrng.integers(len(p['ids']))
        own=np.quantile(p['grid'],.1,axis=0)
        pairprob=np.stack([((panel0[:,pairs[:,0]]<=own[pairs[:,0]])&(panel0[:,pairs[:,1]]<=own[pairs[:,1]])).mean(0) for panel0 in p['panels']]).T
        legs=np.stack([np.flatnonzero(wi) for wi in w])
        signed=np.take_along_axis(w,legs,axis=1)
        gateprob=predict(model_definition,p['features'][None],False) if stage=='audit' else {}
        values=dict(z=z[:,chosen],c=c[chosen],s=s[chosen],chosen=chosen,features=p['features'],ids=p['ids'],legs=legs,weights=signed,
                            selected=np.asarray(selected,dtype=int),predicted_scores=pred,hashes=np.asarray(hashes),beta=w@p['beta'],
                            pairs=pairs,pairprob=pairprob,pair_thresholds=own[pairs],gate_names=np.asarray(list(gateprob)),
                            gate_weights=np.stack([v[0] for v in gateprob.values()]) if gateprob else np.empty((0,4)))
        if path.exists():
            existing=np.load(path)
            for key,value in values.items():np.testing.assert_array_equal(existing[key],value)
        else:np.savez_compressed(path,**values)
        receipt=dest/'ISSUE_RECEIPT.json'
        if not receipt.exists():
            save(receipt,{'date':date,'issue_utc':a.meta['session_issue_utc'][date], 'role':role,'phase':phase,'source_sha256':sha(a.path/'manifest.json'),
                          'design_sha256':sha(out/'DESIGN_FREEZE.json'),'model_freeze_sha256':sha(out/'MODEL_FREEZE.json') if stage=='audit' else None,
                          'maximum_input_session':date,'eligible_symbols':a.tickers[p['ids']], 'canonical_ciks':a.ciks[p['ids']],
                          'forecast_file_sha256':sha(path),'panel_sha256':hashlib.sha256(p['panels'].tobytes()).hexdigest(),
                          'holdings_hashes':hashes,'scored_forecast_query_indices':chosen,'ranker_training_latest_year':ranker.record()['max_training_year'] if phase=='train' else None,
                          'outcome_opened_at_commit':False,'support':p['support']})
        else:assert read(receipt)['forecast_file_sha256']==sha(path)
        # This is deliberately below the durable issue receipt and forecast write.
        actual=a.outcome(t,p['ids'],receipt)
        y=w@np.nan_to_num(actual)
        good=np.isfinite(actual[legs]).all(1)
        y[~good]=np.nan
        A=np.zeros((len(chosen),4,4));b=np.zeros((len(chosen),4));d=np.zeros(len(chosen))
        for j,q in enumerate(chosen):
            if good[q]:A[j],b[j],d[j]=score_coeff(z[:,q],y[q],c[q],s[q])
        family=np.where(chosen<2*ns,0,1)
        if phase=='train':
            arrays=[]
            for indices in selected:
                mapping=np.searchsorted(chosen,indices)
                agg=aggregate(A[mapping],b[mapping],d[mapping],good[indices],16)
                if agg is None:break
                arrays.append(agg)
            if len(arrays)==3:
                trainA=np.stack([ar[0] for ar in arrays]);trainb=np.stack([ar[1] for ar in arrays]);traind=np.stack([ar[2] for ar in arrays])
            else:trainA=np.zeros((3,2,4,4));trainb=np.zeros((3,2,4));traind=np.full((3,2),np.nan)
            target=(np.maximum(c[:2*ns]-y[:2*ns],0)-np.maximum(c[:2*ns,None]-z[0,:2*ns],0).mean(1))/s[:2*ns]
            legal=(t+1<len(a.dates) and str(a.dates[t+1])[:4]==str(year))
            np.savez_compressed(dest/'evaluated.npz',A=trainA,b=trainb,d=traind,features=p['features'],rankx=rx,ranktarget=target,ranker_legal=legal,
                                maturity=str(a.dates[t+1]) if t+1<len(a.dates) else '',good=good,family=np.r_[np.zeros(2*ns,int),np.ones(len(w)-2*ns,int)])
            if legal:ranker.add(rx,target,year)
        else:
            pairgood=np.isfinite(actual[pairs]).all(1)
            pairy=(actual[pairs]<=own[pairs]).all(1).astype(float)
            np.savez_compressed(dest/'evaluated.npz',A=A,b=b,d=d,y=y,good=good,features=p['features'],family=family,pairy=pairy,pairgood=pairgood,
                                maturity=str(a.dates[t+1]) if t+1<len(a.dates) else '')
        save(dest/'EVALUATION_RECEIPT.json',{'evaluated_at':utc(),'issue_receipt_sha256':sha(receipt),'evaluation_sha256':sha(dest/'evaluated.npz'),
              'maturity_session':str(a.dates[t+1]) if t+1<len(a.dates) else None,'fold_legal':phase=='audit' or str(a.dates[t+1])[:4]==str(year),
              'spreads_issued':2*ns,'baskets_issued':len(w)-2*ns,'spreads_scored':int(good[:2*ns].sum()),'baskets_scored':int(good[2*ns:].sum()),
              'unsafe_or_missing_leg_queries':int((~good).sum())})
        counts[phase]=counts.get(phase,0)+1
        if sum(counts.values())%25==0:print(json.dumps({'stage':stage,'date':date,'completed':counts,'seconds':round(time.time()-started,1)}),flush=True)
    # Check every issued bank, including burn-in and any cached/resumed dates.
    bank={}
    for f in sorted((out/'cache').glob('*/*/ISSUE_RECEIPT.json')):
        r=read(f)
        for h in r['holdings_hashes']:
            assert h not in bank or bank[h]==r['phase'], 'Cross-bank signed holdings collision'
            bank[h]=r['phase']
    save(out/f'{stage}_cache_complete.json',{'at':utc(),'counts':counts,'seconds':time.time()-started,'cap':cap,'cross_bank_disjoint':True,'unique_signed_holdings':len(bank)})
    print({'complete':stage,'counts':counts,'seconds':round(time.time()-started,1)},flush=True)


def load_data(cfg,phase):
    out=location(cfg);dates=[];fs=[];AA=[];bb=[];dd=[]
    perquery=[]
    for folder in sorted((out/'cache'/phase).glob('*')):
        if not (folder/'evaluated.npz').exists():continue
        date=folder.name
        e=np.load(folder/'evaluated.npz')
        if phase=='train':
            if date<cfg['fit'][0] or date>cfg['fit'][1] or not bool(e['ranker_legal']) or not np.isfinite(e['d']).all():continue
            A,b,d=e['A'],e['b'],e['d']
        else:
            # Selection/diagnostic targets must mature inside their declared year.
            if phase!='audit' and str(e['maturity'])[:4]!=date[:4]:continue
            A=[];b=[];d=[]
            for family in [0,1]:
                use=e['good']&(e['family']==family)
                if not use.any():break
                A.append(e['A'][use].mean(0));b.append(e['b'][use].mean(0));d.append(e['d'][use].mean())
            if len(A)!=2:continue
            A,b,d=np.asarray(A),np.asarray(b),np.asarray(d)
        dates.append(date);fs.append(e['features']);AA.append(A);bb.append(b);dd.append(d)
    return {'dates':np.array(dates),'features':np.asarray(fs),'A':np.asarray(AA),'b':np.asarray(bb),'d':np.asarray(dd)}


def train(cfg):
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    out=location(cfg);freeze(cfg)
    tr=load_data(cfg,'train');va=load_data(cfg,'validation')
    assert len(tr['dates']) and len(va['dates'])
    center=tr['features'][:,:6].mean(0);scale=np.maximum(tr['features'][:,:6].std(0),1e-8)
    def scale_x(x):return np.c_[(x[:,:6]-center)/scale,x[:,6:]]
    xt,xv=scale_x(tr['features']),scale_x(va['features'])
    # Capacity oracle is computed before any network is fitted.
    oracle={}
    for name,data in [('fit',tr),('validation',va)]:
        A=data['A'][:,0] if name=='fit' else data['A'];b=data['b'][:,0] if name=='fit' else data['b'];d=data['d'][:,0] if name=='fit' else data['d']
        entry={}
        for family,label in enumerate(['spread','basket']):
            for k in [2,3]:
                p=np.stack([simplex_opt(ai,bi,k) for ai,bi in zip(A[:,family],b[:,family])])
                scores=losses(A[:,family,:k,:k],b[:,family,:k],d[:,family],p)
                entry[f'{label}_{k}_mean']=float(scores.mean())
                np.savez_compressed(out/'models'/f'oracle_{name}_{label}_{k}.npz',dates=data['dates'],weights=p,loss=scores)
        oracle[name]=entry
    save(out/'capacity_diagnostic.json',oracle)
    models={};training={}
    meanA=tr['A'][:,0,:,:3,:3].mean((0,1));meanb=tr['b'][:,0,:,:3].mean((0,1))
    const=simplex_opt(meanA,meanb)
    models['constant']={'kind':'constant','weights':const}
    def fit_one(name,arm,features,hidden,seed):
        torch.manual_seed(seed)
        net=(torch.nn.Sequential(torch.nn.Linear(len(features),16),torch.nn.ReLU(),torch.nn.Linear(16,3)) if hidden
             else torch.nn.Linear(len(features),3)).double()
        optim=torch.optim.Adam(net.parameters(),lr=cfg['learning_rate'])
        x=torch.tensor(xt[:,features],dtype=torch.float64);vx=torch.tensor(xv[:,features],dtype=torch.float64)
        A=torch.tensor(tr['A'][:,arm,:,:3,:3].mean(1));b=torch.tensor(tr['b'][:,arm,:,:3].mean(1));d=torch.tensor(tr['d'][:,arm].mean(1))
        vA=torch.tensor(va['A'][:,0,:3,:3]);vb=torch.tensor(va['b'][:,0,:3]);vd=torch.tensor(va['d'][:,0])
        best=np.inf;beststate=None;bestepoch=0;history=[]
        ordergen=np.random.default_rng(seed)
        for epoch in range(1,cfg['epochs']+1):
            net.train();order=ordergen.permutation(len(x))
            for lo in range(0,len(x),cfg['batch_dates']):
                ix=order[lo:lo+cfg['batch_dates']]
                p=torch.softmax(net(x[ix]),dim=-1)
                loss=(torch.einsum('bi,bij,bj->b',p,A[ix],p)-2*(p*b[ix]).sum(1)+d[ix]).mean()
                optim.zero_grad();loss.backward();optim.step()
            net.eval()
            with torch.no_grad():
                p=torch.softmax(net(vx),-1)
                val=float((torch.einsum('bi,bij,bj->b',p,vA,p)-2*(p*vb).sum(1)+vd).mean())
            history.append({'epoch':epoch,'validation_spread':val})
            if val<best:
                best=val;bestepoch=epoch;beststate={k:v.detach().clone() for k,v in net.state_dict().items()}
        net.load_state_dict(beststate)
        weights={k:v.numpy().tolist() for k,v in beststate.items()}
        record={'kind':'hidden' if hidden else 'linear','features':features,'seed':seed,'state':weights,'best_epoch':bestepoch,'validation_spread':best}
        models[name]=record;training[name]=history
        print({'model':name,'epoch':bestepoch,'validation_spread':best},flush=True)
    fit_one('vol_linear',0,[0],False,3011)
    fit_one('portable_linear',0,[0,1,2,3],False,3011)
    for seed in cfg['seeds']:
        for arm,label in [(0,'ordinary'),(1,'challenger'),(2,'permuted')]:
            fit_one(f'{label}_{seed}',arm,[0,1,2,3],True,seed)
            if arm!=2:fit_one(f'context_{label}_{seed}',arm,list(range(8)),True,seed)
    definition={'at':utc(),'feature_center':center,'feature_scale':scale,'models':models,'fit_dates':tr['dates'],'validation_dates':va['dates'],
                'seed_combination':'average losses, not probability vectors'}
    save(out/'models/definition.json',definition);save(out/'models/training.json',training)
    probs=predict(definition,va['features'])
    vals={name:float(losses(va['A'][:,0],va['b'][:,0],va['d'][:,0],p).mean()) for name,p in probs.items()}
    classical=['P0','P1','P2','historical','constant','vol_linear','portable_linear']
    selected=min(classical,key=lambda k:vals[k])
    save(out/'selection.json',{'at':utc(),'classical':selected,'validation_scores':vals,'rule':'minimum primary mean-date spread loss on 2019 only','validation_dates':len(va['dates'])})
    files={str(p.relative_to(out)):sha(p) for p in sorted((out/'models').glob('*'))}
    files['selection.json']=sha(out/'selection.json')
    save(out/'MODEL_FREEZE.json',{'at':utc(),'design_sha256':sha(out/'DESIGN_FREEZE.json'),'files':files,'late_audit_labels_opened':False,'selected_classical':selected})
    print({'selected_classical':selected,'model_freeze':sha(out/'MODEL_FREEZE.json')},flush=True)


def predict(definition,features,include_permuted=True):
    f=np.asarray(features);x=np.c_[(f[:,:6]-definition['feature_center'])/definition['feature_scale'],f[:,6:]]
    result={}
    for j,name in enumerate(['P0','P1','P2','historical']):
        p=np.zeros((len(x),4));p[:,j]=1;result[name]=p
    for name,m in definition['models'].items():
        if name.startswith('permuted') and not include_permuted:continue
        if m['kind']=='constant':p=np.tile(m['weights'],(len(x),1))
        else:
            xx=x[:,m['features']];st={k:np.asarray(v) for k,v in m['state'].items()}
            if m['kind']=='hidden':
                v=np.maximum(xx@st['0.weight'].T+st['0.bias'],0)@st['2.weight'].T+st['2.bias']
            else:v=xx@st['weight'].T+st['bias']
            v-=v.max(1,keepdims=True);p=np.exp(v);p/=p.sum(1,keepdims=True)
        result[name]=np.c_[p,np.zeros(len(p))]
    return result


def bootstrap(candidate,baseline,block,reps,seed):
    # Arrays date x paired seeds; missing date rows are retained in the calendar.
    random=np.random.default_rng(seed);n=len(candidate);vals=[]
    for _ in range(reps):
        starts=random.integers(0,max(n-block+1,1),size=int(np.ceil(n/block)))
        ix=(starts[:,None]+np.arange(block)[None,:]).ravel()[:n]
        ix=np.minimum(ix,n-1)
        seeds=random.integers(candidate.shape[1],size=candidate.shape[1])
        a=np.nanmean(candidate[ix][:,seeds]);b=np.nanmean(baseline[ix][:,seeds])
        vals.append(100*(1-a/b))
    return [float(x) for x in np.quantile(vals,[.025,.975])]


def evaluate(cfg):
    out=location(cfg);definition=read(out/'models/definition.json');selected=read(out/'selection.json')['classical']
    rows=[];secondary=[];support=[];querybanks={};checkpoint_verify=read(out/'MODEL_FREEZE.json')
    for name,value in checkpoint_verify['files'].items():assert sha(out/name)==value
    # No fitting, model choice or ranker updating happens below this point.
    for phase in ['validation','diagnostic','audit']:
        data=load_data(cfg,phase)
        probabilities=predict(definition,data['features'],include_permuted=phase!='audit')
        for j,date in enumerate(data['dates']):
            folder=out/'cache'/phase/date
            e=np.load(folder/'evaluated.npz');f=np.load(folder/'forecast.npz')
            receipt=read(folder/'ISSUE_RECEIPT.json');support.append(receipt['support'])
            for h in receipt['holdings_hashes']:
                assert h not in querybanks or querybanks[h]==phase
                querybanks[h]=phase
            for name,pp in probabilities.items():
                p=pp[j]
                for family,label in enumerate(['spread','basket']):
                    val=float(losses(data['A'][j,family],data['b'][j,family],data['d'][j,family],p))
                    rows.append({'phase':phase,'date':date,'model':name,'family':label,'tail_loss':val})
            # Extra diagnostics on audit only, for the selected comparator and paired neural arms.
            if phase!='audit':continue
            chosen_models=[selected]+[f'{arm}_{seed}' for arm in ['ordinary','challenger','context_ordinary','context_challenger'] for seed in cfg['seeds']]
            for name in dict.fromkeys(chosen_models):
                p=probabilities[name][j];z=f['z'];mass=np.repeat(p/1024,1024)
                diagnostics={0:[],1:[]}
                for q in np.flatnonzero(e['good']):
                    flat=z[:,q].ravel();order=np.argsort(flat,kind='stable')
                    cum=np.cumsum(mass[order]);q10=flat[order[min(np.searchsorted(cum,.1),len(flat)-1)]]
                    y=float(e['y'][q]);c=float(f['c'][q]);s=float(f['s'][q])
                    crps=weighted_crps(flat,mass,y)
                    predprob=float(p@np.mean(z[:,q]<=c,axis=1))
                    predshort=float(p@np.maximum(c-z[:,q],0).mean(1))
                    diagnostics[int(e['family'][q])].append([crps,float(y<=q10),max(q10-y,0),predprob,float(y<=c),predshort,max(c-y,0)])
                pg=e['pairgood'];pairp=f['pairprob']@p
                brier=float(np.mean((pairp[pg]-e['pairy'][pg])**2)) if pg.any() else None
                for family,vs in diagnostics.items():
                    av=np.mean(vs,axis=0)
                    secondary.append(dict(phase=phase,date=date,model=name,family=['spread','basket'][family],crps=av[0],own_breach=av[1],own_severity=av[2],
                                          common_pred_breach=av[3],common_real_breach=av[4],common_pred_shortfall=av[5],common_real_shortfall=av[6],coloss_brier=brier))
            # Match the selected classical *portfolio* mean and variance to each candidate.
            basep=probabilities[selected][j]
            for seed in cfg['seeds']:
                name=f'challenger_{seed}';p=probabilities[name][j];vals=[[],[]]
                for q in np.flatnonzero(e['good']):
                    z=f['z'][:,q];componentmean=z.mean(1);second=(z*z).mean(1)
                    cm=p@componentmean;cv=max(p@second-cm*cm,1e-12)
                    bm=basep@componentmean;bv=max(basep@second-bm*bm,1e-12)
                    zz=cm+(z-bm)*np.sqrt(cv/bv)
                    val=weighted_crps(zz,np.repeat(basep/1024,1024),float(e['y'][q]),float(f['c'][q]),float(f['s'][q]))
                    vals[int(e['family'][q])].append(val)
                for family,v in enumerate(vals):rows.append(dict(phase=phase,date=date,model=f'mv_matched_{seed}',family=['spread','basket'][family],tail_loss=float(np.mean(v))))
        print({'evaluated':phase,'dates':len(data['dates'])},flush=True)
    def csvwrite(path,values):
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    csvwrite(out/'daily_losses.csv',rows);csvwrite(out/'daily_secondary.csv',secondary)
    save(out/'donor_support.json',support)
    decide(cfg,rows)


def decide(cfg,rows=None):
    out=location(cfg)
    if rows is None:
        with (out/'daily_losses.csv').open() as f:rows=list(csv.DictReader(f))
    selected=read(out/'selection.json')['classical']
    source=read(ROOT/cfg['source']/'source.json')
    calendar=np.array([d for d in source['sessions'] if cfg['audit'][0]<=d<=cfg['audit'][1]])
    dates={d:i for i,d in enumerate(calendar)}
    matrix={}
    for r in rows:
        if r['phase']!='audit':continue
        key=(r['model'],r['family'])
        if key not in matrix:matrix[key]=np.full(len(calendar),np.nan)
        matrix[key][dates[r['date']]]=float(r['tail_loss'])
    results={};years={}
    for family in ['spread','basket']:
        candidate=np.stack([matrix[(f'challenger_{s}',family)] for s in cfg['seeds']],axis=1)
        ordinary=np.stack([matrix[(f'ordinary_{s}',family)] for s in cfg['seeds']],axis=1)
        baseline=np.repeat(matrix[(selected,family)][:,None],3,axis=1)
        context=np.stack([matrix[(f'context_challenger_{s}',family)] for s in cfg['seeds']],axis=1)
        context_ordinary=np.stack([matrix[(f'context_ordinary_{s}',family)] for s in cfg['seeds']],axis=1)
        mv=np.stack([matrix[(f'mv_matched_{s}',family)] for s in cfg['seeds']],axis=1)
        for label,aa,bb in [('classical',candidate,baseline),('ordinary',candidate,ordinary),('context_ordinary',context,context_ordinary),('context_classical',context,baseline),('mv_matched',candidate,mv)]:
            gain=100*(1-np.nanmean(aa)/np.nanmean(bb))
            cis={str(block):bootstrap(aa,bb,block,cfg['bootstrap_replicates'],7000+block) for block in cfg['bootstrap_blocks']}
            results[f'{family}_vs_{label}']={'gain_pct':float(gain),'intervals_pct':cis,'candidate_mean':float(np.nanmean(aa)),'baseline_mean':float(np.nanmean(bb)),'scored_dates':int(np.isfinite(aa).all(1).sum()),
                                            'seed_gains_pct':[float(100*(1-np.nanmean(aa[:,j])/np.nanmean(bb[:,j]))) for j in range(3)]}
            for year in np.unique(np.char.substr(calendar,0,4)) if hasattr(np.char,'substr') else sorted(set(d[:4] for d in calendar)):
                use=np.array([d.startswith(str(year)) for d in calendar])
                years[f'{family}_vs_{label}_{year}']=float(100*(1-np.nanmean(aa[use])/np.nanmean(bb[use])))
    r=results['spread_vs_classical'];o=results['spread_vs_ordinary']
    gates={'classical_gain_at_least_1pct':r['gain_pct']>=1.,'classical_63_ci_lower_positive':r['intervals_pct']['63'][0]>0.,'ordinary_gain_positive':o['gain_pct']>0.}
    save(out/'RESULTS.json',{'at':utc(),'selected_classical':selected,'results':results,'year_gains_pct':years,'gates':gates,'run2_authorized_by_rule':all(gates.values()),
                           'decision':'Run locked historical industry replication' if all(gates.values()) else 'Close architecture campaign; retain recentering manuscript',
                           'limitations':['survivor-selected current-vintage conditional universe','2023–26 is inspected project development history','not economic identity migration or causal explanation','marginals identical by construction, not evidence of optimal marginals']})
    print(json.dumps(read(out/'RESULTS.json'),indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','development','train','audit','evaluate','decide']);args=p.parse_args();cfg=read(CONFIG)
    if args.stage=='freeze':freeze(cfg)
    elif args.stage in ['development','audit']:build(args.stage,cfg)
    elif args.stage=='train':
        (location(cfg)/'models').mkdir(parents=True,exist_ok=True);train(cfg)
    elif args.stage=='evaluate':evaluate(cfg)
    else:decide(cfg)


if __name__=='__main__':main()
