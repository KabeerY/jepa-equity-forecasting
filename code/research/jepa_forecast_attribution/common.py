"""Array mathematics and calendar aggregation for the November 30 brief."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/research/jepa_forecast_attribution_2026-11-30_v1'
REVIEW = ROOT / 'docs/research_examples/2026-11-30/jepa_forecast_attribution'
BRIEF = ROOT / 'docs/proposals/2026-11-30-jepa-forecast-attribution'
if not (BRIEF / 'FROZEN_INPUTS.json').exists():
    BRIEF = ROOT / 'experiments/results/E25'

def protocol_source():
    original = BRIEF / 'SOL_EXPERIMENT_BRIEF.md'
    return original if original.exists() else ROOT / 'docs/experiments/attribution_protocol.md'

E21 = ROOT / 'artifacts/research/worldline_final_2026-11-16_v1'
ANNUAL = ROOT / 'artifacts/research/worldline_final_build_2026-11-17_v1'
QUALIFIED = ROOT / 'artifacts/research/worldline_final_corrected_2026-11-17_v2'
HORIZONS = (1, 5, 20)
SEEDS = tuple(range(161161, 161166))

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, Path): return str(x.relative_to(ROOT)) if x.is_relative_to(ROOT) else str(x)
    if isinstance(x, float) and not np.isfinite(x): return None
    return x

def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(clean(value),indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)

def utc(): return datetime.now(timezone.utc).isoformat()

def load_data(folder):
    return {k:np.load(Path(folder)/(k+'.npy'),mmap_mode='r')
            for k in ('issue','asset','role','target','target_mask')}

def subset(data, ids): return {k:np.asarray(v)[ids] for k,v in data.items()}

def load_parameters(path, ids=None, normalize=True):
    with np.load(path,allow_pickle=False) as z:
        p=tuple(np.array(z[k] if ids is None else z[k][ids],copy=True)
                for k in ('weights','location','scale'))
    assert p[0].shape==p[1].shape==p[2].shape
    assert np.isfinite(np.stack(p)).all()
    assert (p[0]>=0).all() and (p[2]>0).all()
    assert np.max(np.abs(p[0].astype(float).sum(-1)-1))<=5e-7
    return normalized(p) if normalize else p

def normalized(p):
    w,m,s=(np.asarray(x,dtype=np.float64) for x in p)
    total=w.sum(-1,keepdims=True)
    assert np.max(np.abs(total-1))<=5e-7
    return w/total,m,s

def moments(p):
    w,m,s=p
    mean=(w*m).sum(-1)
    variance=(w*(s*s+(m-mean[...,None])**2)).sum(-1)
    assert (variance>0).all()
    return mean,variance

def gaussian(p):
    m,v=moments(p)
    return np.ones(m.shape+(1,)),m[...,None],np.sqrt(v)[...,None]

def exchange_spread(center, donor, shape, factors):
    _,vd=moments(donor);ms,vs=moments(shape)
    ratio=np.sqrt(vd/vs)*np.asarray(factors)[None,:]
    w,m,s=shape
    return w,center[...,None]+ratio[...,None]*(m-ms[...,None]),ratio[...,None]*s

def common_center(p,center):
    m,_=moments(p)
    return p[0],p[1]-m[...,None]+center[...,None],p[2]

def cdf(y,p):
    w,m,s=p
    return (w*ndtr((np.asarray(y)[...,None]-m)/s)).sum(-1)

def normal_absolute(delta,sd):
    z=delta/sd
    return sd*np.sqrt(2/np.pi)*np.exp(-.5*z*z)+delta*(2*ndtr(z)-1)

def crps(y,p):
    w,m,s=p
    first=(w*normal_absolute(np.asarray(y)[...,None]-m,s)).sum(-1)
    out=np.zeros_like(first)
    for k in range(w.shape[-1]):
        for j in range(w.shape[-1]):
            out+=w[...,k]*w[...,j]*normal_absolute(m[...,k]-m[...,j],np.sqrt(s[...,k]**2+s[...,j]**2))
    return first-.5*out

def nll(y,p):
    w,m,s=p
    return -logsumexp(np.log(np.maximum(w,1e-300))-np.log(s)-.5*np.log(2*np.pi)
                      -.5*((np.asarray(y)[...,None]-m)/s)**2,axis=-1)

def quantile(probability,p,iterations=44):
    """Vectorized bisection; no per-row root solver."""
    w,m,s=p;probability=np.asarray(probability)
    if m.shape[-1]==1:
        return m[...,0]+s[...,0]*ndtri(probability)
    lo=(m-12*s).min(-1);hi=(m+12*s).max(-1)
    for _ in range(iterations):
        mid=(lo+hi)*.5;below=cdf(mid,p)<probability
        lo=np.where(below,mid,lo);hi=np.where(below,hi,mid)
    return (lo+hi)*.5

def metric_arrays(y,p,diagnostics=False):
    values={'CRPS':crps(y,p),'NLL':nll(y,p)}
    if diagnostics:
        mean,_=moments(p);prob=1-cdf(np.zeros_like(y),p)
        lo=quantile(.1,p);med=quantile(.5,p);hi=quantile(.9,p)
        values.update({'MAE_mean_log_return':np.abs(y-mean),'MAE_median_log_return':np.abs(y-med),
            'coverage80':((y>=lo)&(y<=hi)).astype(float),'width80_log_return':hi-lo,
            'direction_Brier':(prob-(y>0))**2,'direction_accuracy':((prob>=.5)==(y>0)).astype(float)})
    return values

def daily_array(data, values, role=None):
    dates,inverse=np.unique(data['issue'],return_inverse=True)
    values=np.asarray(values)
    if values.ndim==1: values=values[:,None]
    masks=np.asarray(data['target_mask'])
    if values.shape[1]==1: masks=masks[:,2,None]
    result=np.full((len(dates),values.shape[1]),np.nan)
    for j in range(values.shape[1]):
        mask=masks[:,j].copy()
        if role is not None:mask&=data['role']==role
        assert np.isfinite(values[mask,j]).all()
        count=np.bincount(inverse[mask],minlength=len(dates))
        total=np.bincount(inverse[mask],weights=values[mask,j],minlength=len(dates))
        result[:,j]=np.divide(total,count,out=np.full(len(dates),np.nan),where=count>0)
    return result

def score_daily(data,p,reference,diagnostics=False,role=None):
    values=metric_arrays(np.asarray(data['target'],float),p,diagnostics)
    daily={k:daily_array(data,v,role) for k,v in values.items()}
    report={str(h):{'dates':int(np.isfinite(daily['CRPS'][:,j]).sum()),
        'outcomes':int((data['target_mask'][:,j] & (True if role is None else data['role']==role)).sum()),
        **{k:float(np.nanmean(v[:,j])) for k,v in daily.items()}} for j,h in enumerate(HORIZONS)}
    normalized_crps=daily['CRPS']/np.asarray(reference)[None,:]
    return float(np.nanmean(normalized_crps,axis=0).mean()),normalized_crps,report

def equal_date_weights(data,j,roles=('fit','issuer_validation')):
    ids=np.flatnonzero(np.isin(data['role'],roles)&data['target_mask'][:,j])
    dates,inverse,count=np.unique(data['issue'][ids],return_inverse=True,return_counts=True)
    return ids,1/(len(dates)*count[inverse]),len(dates)

def spread_factors(data,p,center):
    _,variance=moments(p);out=[];records=[]
    for j,h in enumerate(HORIZONS):
        ids,weight,ndate=equal_date_weights(data,j)
        raw=float(np.sqrt(weight@((data['target'][ids,j]-center[ids,j])**2/variance[ids,j])))
        k=float(np.clip(raw,.5,3));out.append(k)
        records.append({'horizon':h,'k':k,'unbounded_k':raw,'dates':ndate,'rows':len(ids)})
    return np.array(out),records

def calendar_indices(sessions,block,rng):
    # Identical logic to worldline_final.assessment.calendar_indices (archived).
    years=np.asarray([str(date)[:4] for date in sessions])
    dates=np.asarray(sessions,dtype='datetime64[D]')
    split=np.flatnonzero((years[1:]!=years[:-1])|(np.diff(dates).astype(int)>7))+1
    groups=np.split(np.arange(len(sessions)),split);pieces=[]
    for group in groups:
        length=min(block,len(group));blocks=int(np.ceil(len(group)/length))
        starts=rng.integers(0,len(group)-length+1,size=blocks)
        pieces.append(np.concatenate([group[s:s+length] for s in starts])[:len(group)])
    return np.concatenate(pieces)

def bootstrap_scores(arrays,sessions,block,seed,draws=5000):
    """Same paired calendar/seed sampling, reduced with frequency weights."""
    shape=next(iter(arrays.values())).shape
    assert len(shape)==3 and shape[1]==len(sessions)
    valid=np.isfinite(next(iter(arrays.values()))[0])
    for a in arrays.values():
        assert a.shape==shape and np.array_equal(np.isfinite(a),np.broadcast_to(valid,a.shape))
    rng=np.random.default_rng(seed)
    date_counts=np.zeros((draws,shape[1]),float);seed_counts=np.zeros((draws,shape[0]),float)
    for first in range(0,draws,64):
        count=min(64,draws-first)
        dates=[calendar_indices(sessions,block,rng) for _ in range(count)]
        seeds=rng.integers(0,shape[0],size=(count,shape[0])) if shape[0]>1 else np.zeros((count,1),int)
        for j,(date,ss) in enumerate(zip(dates,seeds)):
            date_counts[first+j]=np.bincount(date,minlength=shape[1])
            seed_counts[first+j]=np.bincount(ss,minlength=shape[0])/shape[0]
    denominator=date_counts@valid.astype(float)
    result={}
    for name,a in arrays.items():
        numerator=np.zeros((draws,shape[2]))
        for s in range(shape[0]):
            numerator+=(date_counts@np.nan_to_num(a[s]))*seed_counts[:,s,None]
        result[name]=(numerator/denominator).mean(axis=1)
    return result

def estimate(point,draws,units='normalized CRPS units'):
    return {'point':float(point),'CI95':np.quantile(draws,[.025,.975]).tolist(),
            'CI97_5':np.quantile(draws,[.0125,.9875]).tolist(),'units':units}

def contrast(arrays,draws,candidate,control,units='normalized CRPS units',primary=False):
    a=float(np.nanmean(arrays[candidate],axis=(0,1)).mean())
    b=float(np.nanmean(arrays[control],axis=(0,1)).mean())
    relative=(draws[control]-draws[candidate])/draws[control]
    result={'candidate':candidate,'control':control,'candidate_score':a,'control_score':b,
            'absolute_gain':estimate(b-a,draws[control]-draws[candidate],units),
            'relative_gain':estimate((b-a)/b,relative,'fraction of control score')}
    if primary:
        result['material_1pct_and_positive_adjusted_lower']=bool((b-a)/b>=.01 and np.quantile(relative,.0125)>0)
    return result
