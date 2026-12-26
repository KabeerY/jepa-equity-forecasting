"""Delayed, cross-issuer interval adaptation with explicit issue/maturity receipts."""
from __future__ import annotations
import json
from datetime import datetime, time
from zoneinfo import ZoneInfo
import numpy as np
from .common import *

def weighted_quantile(values,weights,q):
    order=np.argsort(values,kind='stable')
    return float(values[order][np.searchsorted(np.cumsum(weights[order]),q,side='left')])

def static_alpha(data,p):
    ids,weights,dates=equal_date_weights(data,2,('fit',))
    sub=tuple(a[ids] for a in p)
    pit=cdf(np.asarray(data['target'][ids,2],float),sub)
    a=float(np.clip(weighted_quantile(2*np.minimum(pit,1-pit),weights,.2),.02,.5))
    return a,{'level':a,'dates':dates,'rows':len(ids),'calibration_roles':['fit'],
              'quantile':'equal-date weighted left-continuous empirical 20th percentile'}

def timestamp(day,clock):
    return datetime.combine(datetime.fromisoformat(str(day)).date(),clock,
                            ZoneInfo('America/New_York')).isoformat()

def replay_levels(data,p,sessions,initial,gamma):
    """Precomputed PIT values are accessed for feedback only at maturity.

    Queue starts empty. No counterfactual pre-calibration intervals are inserted.
    Target masks are applied in the feedback branch, on the maturity date.
    """
    issues=np.asarray(data['issue'],int);dates=np.unique(issues)
    pit=cdf(np.asarray(data['target'][:,2],float),p)
    cohorts={int(o):np.flatnonzero(issues==o) for o in dates}
    pending={};levels={};records=[];a=float(initial)
    for current in range(int(dates.min()),int(dates.max())+1):
        if current in pending:
            origin,issued=pending.pop(current)
            ids=cohorts[origin]
            valid=(data['role'][ids]=='fit')&data['target_mask'][ids,2]
            eligible=ids[valid];before=a
            error=None
            if len(eligible):
                error=float(np.mean((pit[eligible]<issued/2)|(pit[eligible]>1-issued/2)))
                a=float(np.clip(a+gamma*(.2-error),.02,.5))
            records.append({'event':'feedback','origin_session':str(sessions[origin]),
                'maturity_session':str(sessions[current]),'origin_index':origin,'maturity_index':current,
                'origin_issue_at':timestamp(sessions[origin],time(18)),
                'maturity_available_by':timestamp(sessions[current],time(16)),
                'update_at':timestamp(sessions[current],time(17,59,59)),
                'issued_alpha':issued,'feedback_role':'fit','eligible_issuers':len(eligible),
                'miss_fraction':error,'state_before':before,'state_after':a})
        if current in cohorts:
            levels[current]=a
            pending[current+20]=(current,a)
            records.append({'event':'issue','origin_session':str(sessions[current]),'origin_index':current,
                'issue_at':timestamp(sessions[current],time(18)),'alpha':a,'gamma':float(gamma),
                'scheduled_maturity_index':current+20,
                'scheduled_maturity_session':str(sessions[current+20]) if current+20<len(sessions) else None,
                'all_fit_rows_queued_before_outcome_mask_is_checked':int(np.sum(data['role'][cohorts[current]]=='fit'))})
    issued=np.asarray([levels[int(o)] for o in issues])
    return issued,records

def endpoints(p,alpha):
    return quantile(np.asarray(alpha)/2,p),quantile(1-np.asarray(alpha)/2,p)

def interval_daily(data,lower,upper,role):
    y=np.asarray(data['target'][:,2],float)
    arrays={'coverage':((y>=lower)&(y<=upper)).astype(float),
            'width_log_return':upper-lower,
            'interval_score80_log_return':upper-lower+10*np.maximum(lower-y,0)+10*np.maximum(y-upper,0)}
    return {k:daily_array(data,v,role)[:,0] for k,v in arrays.items()}

def run_intervals(data,p,sessions,a0,gamma,roles=('issuer_holdout',),folder=None):
    before=hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in p)).hexdigest()
    issued,receipts=replay_levels(data,p,sessions,a0,gamma)
    bounds={'central':endpoints(p,.2),'static':endpoints(p,a0),'adaptive':endpoints(p,issued)}
    reports={};daily={}
    for role in roles:
        reports[role]={};daily[role]={}
        for key,(lo,hi) in bounds.items():
            x=interval_daily(data,lo,hi,role)
            reports[role][key]={k:float(np.nanmean(v)) for k,v in x.items()}
            daily[role][key]=x
    after=hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in p)).hexdigest()
    assert before==after
    if gamma==0:
        np.testing.assert_array_equal(bounds['static'][0],bounds['adaptive'][0])
        np.testing.assert_array_equal(bounds['static'][1],bounds['adaptive'][1])
    if folder is not None:
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        with (folder/'cohort_receipts.jsonl').open('w') as f:
            for record in receipts:f.write(json.dumps(clean(record),sort_keys=True)+'\n')
        np.savez_compressed(folder/'issued_intervals.npz',issue=data['issue'],asset=data['asset'],role=data['role'],
                            alpha=issued,**{kind+'_'+edge:value for kind,pair in bounds.items()
                                          for edge,value in zip(('lower','upper'),pair)})
    return reports,daily,{'cdf_parameters_sha256_before':before,'cdf_parameters_sha256_after':after,
        'distribution_CRPS_NLL_unchanged_by_construction':True,'issue_events':sum(r['event']=='issue' for r in receipts),
        'feedback_events':sum(r['event']=='feedback' for r in receipts),'initial_alpha':a0,'gamma':gamma,
        'feedback_timing':'20th subsequent archived exchange session; available by 16:00 ET, update 17:59:59 ET, issue 18:00 ET',
        'availability_time_is_a_conservative_close_bound_not_a_half_day_close_claim':True,
        'feedback_from_heldout_issuers':0,'state_resets_per_fold':True,'initial_pending_queue':'empty'}
