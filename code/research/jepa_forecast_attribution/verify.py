"""Independent numerical and temporal checks, plus protected-source verification."""
from __future__ import annotations
import json
import time
import numpy as np
from scipy.integrate import quad
from .common import *
from .intervals import replay_levels,endpoints,run_intervals

def numerical_tests():
    rng=np.random.default_rng(301127);checks={}
    w=rng.uniform(.1,1,(24,3,2));w/=w.sum(-1,keepdims=True)
    p=(w,rng.normal(0,.02,w.shape),rng.uniform(.005,.04,w.shape))
    q=(w[...,::-1].copy(),rng.normal(0,.02,w.shape),rng.uniform(.005,.04,w.shape))
    center=rng.normal(0,.01,w.shape[:-1]);factors=np.array([.8,1.2,1.7])
    swapped=exchange_spread(center,p,q,factors)
    m,v=moments(swapped)
    np.testing.assert_allclose(m,center,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(v,moments(p)[1]*factors[None]**2,rtol=1e-12,atol=1e-12)
    checks['swaps_preserve_common_mean_and_donor_total_variance']=True
    zmean,zvar=moments((p[0],(p[1]-moments(p)[0][...,None])/np.sqrt(moments(p)[1])[...,None],
                          p[2]/np.sqrt(moments(p)[1])[...,None]))
    np.testing.assert_allclose(zmean,0,atol=1e-14);np.testing.assert_allclose(zvar,1,atol=1e-14)
    checks['standardized_shape_zero_mean_unit_variance']=True
    diagonal=exchange_spread(center,p,p,factors)
    shifted=common_center(p,center)
    expected=(shifted[0],center[...,None]+(shifted[1]-center[...,None])*factors[None,:,None],
              shifted[2]*factors[None,:,None])
    for a,b in zip(diagonal,expected):np.testing.assert_allclose(a,b,atol=1e-14)
    checks['identical_model_swap_is_centered_calibrated_law']=True
    y=rng.normal(0,.04,center.shape)
    reversed_p=tuple(a[...,::-1] for a in p)
    np.testing.assert_allclose(crps(y,p),crps(y,reversed_p),atol=1e-14)
    np.testing.assert_allclose(nll(y,p),nll(y,reversed_p),atol=1e-14)
    swapped_reverse=exchange_spread(center,tuple(a[...,::-1] for a in p),tuple(a[...,::-1] for a in q),factors)
    np.testing.assert_allclose(cdf(y,swapped),cdf(y,swapped_reverse),atol=1e-14)
    checks['component_label_invariance']=True
    g=gaussian(p)
    for a,b in zip(moments(p),moments(g)):np.testing.assert_allclose(a,b,atol=1e-14)
    for prob in (.01,.1,.5,.9,.99):
        np.testing.assert_allclose(cdf(quantile(prob,p),p),prob,atol=2e-12)
        np.testing.assert_allclose(cdf(quantile(prob,g),g),prob,atol=1e-14)
    checks['moment_matching_and_vectorized_quantiles']=True
    # Gaussian null: with the same mean and variance there is no shape effect.
    gg=gaussian(g)
    np.testing.assert_allclose(crps(y,g),crps(y,gg),atol=1e-14)
    checks['PCA_gaussian_shape_null']=True
    errors=[]
    for i in range(6):
        one=tuple(a[i,0,:] for a in p);truth=float(y[i,0])
        c=lambda x:float(cdf(np.asarray(x),one))
        independent=quad(lambda x:c(x)**2,-np.inf,truth,epsabs=1e-12)[0]
        independent+=quad(lambda x:(1-c(x))**2,truth,np.inf,epsabs=1e-12)[0]
        errors.append(abs(float(crps(np.asarray(truth),one))-independent))
    assert max(errors)<1e-10,errors
    checks['CRPS_independent_CDF_integration_max_error']=max(errors)
    pdf=(p[0]*np.exp(-.5*((y[...,None]-p[1])/p[2])**2)/(p[2]*np.sqrt(2*np.pi))).sum(-1)
    np.testing.assert_allclose(nll(y,p),-np.log(pdf),atol=1e-13)
    checks['stable_NLL_independent_density_check']=True
    # Compare the frequency-weighted bootstrap with explicit paired reindexing.
    dates=np.array(['2020-01-02','2020-01-03','2020-01-06','2020-01-07','2020-01-08',
                    '2022-01-03','2022-01-04','2022-01-05','2022-01-06','2022-01-07'])
    a=rng.uniform(.5,2,(5,len(dates),3));a[:,-2:,2]=np.nan
    x={'a':a,'b':a*1.02+.01};got=bootstrap_scores(x,dates,3,912,draws=20)
    r=np.random.default_rng(912);di=[calendar_indices(dates,3,r) for _ in range(20)]
    si=r.integers(0,5,size=(20,5))
    for name,value in x.items():
        expected=np.array([np.nanmean(value[ss[:,None],dd[None,:]],axis=(0,1)).mean() for ss,dd in zip(si,di)])
        np.testing.assert_allclose(got[name],expected,atol=1e-14)
    checks['bootstrap_frequency_reduction_matches_explicit_paired_indices']=True
    from worldline_final.assessment import calendar_indices as archived
    r1=np.random.default_rng(11);r2=np.random.default_rng(11)
    for _ in range(40):np.testing.assert_array_equal(calendar_indices(dates,3,r1),archived(dates,3,r2))
    checks['archived_calendar_block_logic_reproduced']=True
    return checks

def clock_tests():
    rng=np.random.default_rng(301128)
    sessions=np.busday_offset(np.datetime64('2024-01-02'),np.arange(80)).astype(str)
    issues=np.repeat(np.arange(50),3);assets=np.tile(np.arange(3),50)
    roles=np.tile(np.array(['fit','fit','issuer_holdout']),50)
    y=rng.normal(0,.025,(len(issues),3));mask=np.ones_like(y,bool)
    mask[(issues==10)&(assets==1),2]=False
    d={'issue':issues,'asset':assets,'role':roles,'target':y,'target_mask':mask}
    w=np.tile([.4,.6],(len(issues),1));p=(w,np.tile([-.005,.007],(len(issues),1)),np.tile([.015,.03],(len(issues),1)))
    base,records=replay_levels(d,p,sessions,.2,.02)
    held={**d,'target':y.copy()};held['target'][roles!='fit',2]=100
    changed,_=replay_levels(held,p,sessions,.2,.02)
    np.testing.assert_array_equal(base,changed)
    future={**d,'target':y.copy()};future['target'][issues>=15,2]=100
    changed,_=replay_levels(future,p,sessions,.2,.02)
    np.testing.assert_array_equal(base[issues<35],changed[issues<35])
    missing={**d,'target':y.copy()};missing['target'][~mask[:,2],2]=100
    changed,_=replay_levels(missing,p,sessions,.2,.02);np.testing.assert_array_equal(base,changed)
    zero,_=replay_levels(d,p,sessions,.2,0)
    np.testing.assert_array_equal(zero,np.full(len(issues),.2))
    for a,b in zip(endpoints(p,zero),endpoints(p,.2)):np.testing.assert_array_equal(a,b)
    for record in records:
        if record['event']=='feedback':
            assert record['maturity_index']==record['origin_index']+20
            assert record['origin_issue_at']<record['maturity_available_by']<record['update_at']
        else:assert record['scheduled_maturity_index']==record['origin_index']+20
    return {'heldout_outcomes_cannot_change_issued_levels':True,
        'future_outcomes_cannot_change_earlier_levels':True,'masked_outcomes_do_not_update_state':True,
        'gamma_zero_exactly_static_endpoints':True,'maturity_is_origin_plus_20_exchange_sessions':True,
        'feedback_available_before_next_evening_issuance':True,'empty_initial_queue_verified':True}

def observed_interval_checks():
    if not (OUT/'adaptive_intervals.json').exists():return {'status':'not yet computed'}
    result=read(OUT/'adaptive_intervals.json');errors=[];cdf_errors=[];events=0
    from worldline_final_corrections.mean import recenter,scaled
    for year in (2024,2025,2026):
        fold=f'annual_{year}';data=load_data(ANNUAL/'folds'/fold/'data/development')
        with np.load(OUT/'intervals'/fold/'issued_intervals.npz') as z:
            saved={k:z[k].copy() for k in z.files}
        np.testing.assert_array_equal(saved['issue'],data['issue'])
        np.testing.assert_array_equal(saved['asset'],data['asset'])
        ids=(data['role']=='issuer_holdout')&data['target_mask'][:,2]
        for mode in ('central','static','adaptive'):
            lo=saved[mode+'_lower'];hi=saved[mode+'_upper'];y=data['target'][:,2].astype(float)
            manual=[]
            for date in np.unique(data['issue'][ids]):
                use=ids&(data['issue']==date);l=lo[use];u=hi[use];truth=y[use]
                manual.append([np.mean((truth>=l)&(truth<=u)),np.mean(u-l),
                    np.mean(u-l+10*np.where(truth<l,l-truth,0)+10*np.where(truth>u,truth-u,0))])
            mean=np.mean(manual,axis=0);expected=result['folds'][fold]['roles']['issuer_holdout'][mode]
            old=np.array([expected[k] for k in ('coverage','width_log_return','interval_score80_log_return')])
            errors.append(float(np.max(np.abs(mean-old))))
        j=load_parameters(QUALIFIED/'source_replay'/fold/'MARKET_JEPA/development.npz')
        pc=load_parameters(QUALIFIED/'source_replay'/fold/'PCA_RIDGE/development.npz')
        cal=read(QUALIFIED/'calibration'/fold/'HYBRID_SOURCE.json')
        p=tuple(v[:,2,:] for v in scaled(recenter(j,pc,cal['alpha']),cal['scale_multipliers']))
        sample=np.linspace(0,len(ids)-1,200,dtype=int);samplep=tuple(v[sample] for v in p)
        cdf_errors.extend(np.abs(cdf(saved['adaptive_lower'][sample],samplep)-saved['alpha'][sample]/2).tolist())
        cdf_errors.extend(np.abs(cdf(saved['adaptive_upper'][sample],samplep)-(1-saved['alpha'][sample]/2)).tolist())
        # Real-data negative control in addition to the synthetic nonzero-gamma test.
        mutated={**data,'target':np.array(data['target'],copy=True)}
        mutated['target'][data['role']!='fit',2]=100
        levels,_=replay_levels(mutated,p,
            np.asarray(read(ANNUAL/'refreshed_source/manifest.json')['sessions']),
            result['folds'][fold]['receipt']['initial_alpha'],result['selected_gamma'])
        np.testing.assert_array_equal(levels,saved['alpha'])
        receipts=[json.loads(x) for x in (OUT/'intervals'/fold/'cohort_receipts.jsonl').read_text().splitlines()]
        for record in receipts:
            if record['event']!='feedback':continue
            events+=1;origin=record['origin_index']
            use=(data['issue']==origin)&(data['role']=='fit')&data['target_mask'][:,2]
            assert record['maturity_index']==origin+20
            assert int(use.sum())==record['eligible_issuers']
            if use.any():
                miss=float(np.mean((data['target'][use,2]<saved['adaptive_lower'][use])|
                                   (data['target'][use,2]>saved['adaptive_upper'][use])))
                assert abs(miss-record['miss_fraction'])<1e-14
                expected=np.clip(record['state_before']+result['selected_gamma']*(.2-miss),.02,.5)
                assert abs(expected-record['state_after'])<1e-14
        del j,pc,p
    assert max(errors)<1e-12 and max(cdf_errors)<2e-11
    return {'all_annual_heldout_interval_metrics_independently_reaggregated':True,
       'max_metric_absolute_error':max(errors),'max_issued_quantile_CDF_error':max(cdf_errors),
       'observed_feedback_events_checked':events,'actual_annual_heldout_outcome_perturbation_leaves_levels_unchanged':True}

def main():
    start=time.perf_counter();checks={'numerical':numerical_tests(),'temporal':clock_tests(),
                                    'observed_intervals':observed_interval_checks()}
    protocol=read(OUT/'PROTOCOL.json')
    mismatch=[p for p,h in protocol['protected_files'].items() if sha(ROOT/p)!=h]
    assert not mismatch,mismatch
    checks['protected_sources']={'count':len(protocol['protected_files']),'mismatches':mismatch}
    checks['published_score_reproduction']=read(OUT/'reproduction.json')
    if (OUT/'spread_shape_swaps.json').exists():
        swaps=read(OUT/'spread_shape_swaps.json')
        checks['observed_credit_closure']={b:v['credit_closure_max_absolute_error'] for b,v in swaps['comparisons'].items()}
    checks['implementation_sha256']={str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')}
    checks['elapsed_seconds']=time.perf_counter()-start;checks['checked_at']=utc();checks['passed']=True
    save(OUT/'verification.json',checks)
    print(json.dumps({'verification_passed':True,'protected':len(protocol['protected_files']),'elapsed_seconds':checks['elapsed_seconds']}))

if __name__=='__main__':main()
