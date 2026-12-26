"""Execute the fixed November 30 study; all outputs are in a new namespace."""
from __future__ import annotations
import argparse
import gc
import sys
import time
import numpy as np
from .common import *
from .intervals import static_alpha,run_intervals
from worldline_final_corrections.mean import fit_mean,fit_scale,recenter,scaled

INV=read(BRIEF/'FROZEN_INPUTS.json')

def log(stage,**kwargs):
    record={'at':utc(),'stage':stage,**kwargs}
    print(json.dumps(clean(record)),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'timing_receipts.jsonl').open('a') as f:f.write(json.dumps(clean(record))+'\n')
    save(OUT/'STATUS.json',record)

def e21_path(arm,seed,fold):
    return E21/'predictions'/INV['E21']['native_prediction_directories'][arm][str(seed)]/(fold+'.npz')

def source_sessions(annual=False):
    p=(ANNUAL/'refreshed_source/manifest.json') if annual else (ROOT/INV['E21']['source_calendar'])
    return np.asarray(read(p)['sessions'])

def preflight():
    OUT.mkdir(parents=True,exist_ok=True);REVIEW.mkdir(parents=True,exist_ok=True)
    mismatch=[p for p,h in INV['sha256'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=h]
    assert not mismatch,mismatch
    protected=dict(INV['sha256'])
    for p in (ROOT/'papers/jepa_recentering_2026-11-18').rglob('*'):
        if p.is_file():protected[str(p.relative_to(ROOT))]=sha(p)
    protocol={'at':utc(),'brief_sha256':sha(protocol_source()),
        'input_inventory_sha256':sha(BRIEF/'FROZEN_INPUTS.json'),'verified_inventory_files':len(INV['sha256']),
        'protected_files':protected,'horizons':[1,5,20],'matched_seeds':SEEDS,
        'matched_roles':{'calibration':['fit','issuer_validation'],'scoring':['fit']},
        'annual_roles':{'calibration':['fit','issuer_validation'],'scoring':['issuer_holdout']},
        'bootstrap':{'draws':5000,'blocks':[21,63,126],'matched_seed':161166,'annual_seed':171180,
                     'resampling':'calendar blocks within year/continuous segment; paired training-seed indices for E21'},
        'primary_gate':{'minimum_relative_gain':.01,'two_adjusted_two_sided_CI':.975,'both_controls_required':True},
        'interval_gamma_grid':[0,.005,.02,.05],'interval_target_coverage':.8,
        'interval_gamma_selection':'July–December 2020 issuer_validation; fit-only matured feedback; smaller-gamma tie',
        'quantile_iterations':44,'new_weight_sum_tolerance':5e-7,'new_geometry':'float64, normalize roundoff only',
        'neural_optimizer_updates':0,'external_downloads_for_experiment':0,
        'manuscript_edits':False,'submission':False,'prospective_evidence':False,
        'evidence_limits':['survivor-selected universe','modern-vintage inputs','already-inspected overlapping retrospective eras'],
        'implementation':{str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')}}
    old=OUT/'PROTOCOL.json'
    if old.exists():
        prior=read(old)
        assert prior['brief_sha256']==protocol['brief_sha256']
        assert prior['input_inventory_sha256']==protocol['input_inventory_sha256']
    save(old,protocol)
    checks={}
    for study,base,sessions in [('E21',E21,source_sessions()),('annual2024',ANNUAL/'folds/annual_2024',source_sessions(True)),
                              ('annual2025',ANNUAL/'folds/annual_2025',source_sessions(True)),('annual2026',ANNUAL/'folds/annual_2026',source_sessions(True))]:
        checks[study]={}
        for fold in ('calibrate','development'):
            d=load_data(base/'data'/fold);issues=np.asarray(d['issue'],int)
            assert np.all(issues[1:]>=issues[:-1])
            pair=np.stack((issues,d['asset']),axis=1)
            assert len(np.unique(pair,axis=0))==len(pair)
            assert len({len(x) for x in d.values()})==1
            assert not np.any(np.char.startswith(sessions[issues],'2021'))
            for j,h in enumerate(HORIZONS):
                valid=np.asarray(d['target_mask'][:,j]);idx=issues[valid]
                assert (idx+h<len(sessions)).all()
                assert np.isfinite(d['target'][valid,j]).all()
                assert not np.any(np.char.startswith(sessions[idx+h],'2021'))
                assert np.max((sessions[idx+h].astype('datetime64[D]')-sessions[idx].astype('datetime64[D]')).astype(int))<60
            checks[study][fold]={'rows':len(issues),'first_issue':sessions[issues.min()],'last_issue':sessions[issues.max()],
                 'eligible_outcomes':d['target_mask'].sum(0),'unique_dates':len(np.unique(issues))}
        cal=load_data(base/'data/calibrate');dev=load_data(base/'data/development')
        for j,h in enumerate(HORIZONS):
            valid=np.isin(cal['role'],['fit','issuer_validation'])&cal['target_mask'][:,j]
            assert int((cal['issue'][valid]+h).max())<int(dev['issue'].min())
    save(OUT/'input_checks.json',checks)
    log('preflight_pass',verified_files=len(INV['sha256']),protected_files=len(protected))

def reproduce():
    """Recompute scores from original parameters, including legacy precision."""
    data=load_data(E21/'data/development');ids=np.flatnonzero(data['role']=='fit');d=subset(data,ids)
    reference=np.asarray(read(E21/'target_normalization.json')['crps_reference'])
    records=[];raw={a:[] for a in ('SUP','FIXED','MARKET_JEPA')};worst=0.
    for seed in SEEDS:
        for arm in raw:
            name=INV['E21']['native_prediction_directories'][arm][str(seed)]
            p=load_parameters(e21_path(arm,seed,'development'),ids,False)
            expected=read(E21/'scores'/name/'complete.json')['roles']['fit']
            factor=np.asarray(read(E21/'scores'/name/'calibration.json')['scale_multipliers'])
            # Exact historic E21 rule: clip component widths, cast back to float32.
            calibrated=(p[0],p[1],np.clip(p[2]*factor[None,:,None],1e-5,3).astype(np.float32))
            for key,pars in [('raw',p),('calibrated',calibrated)]:
                value,_,_=score_daily(d,tuple(np.asarray(x,float) for x in pars),reference)
                error=abs(value-expected[key]['forecast_score']);worst=max(worst,error)
                assert error<2e-7,(arm,seed,key,value,expected[key]['forecast_score'])
                records.append({'study':'E21','arm':arm,'seed':seed,'variant':key,'score':value,
                                'archived':expected[key]['forecast_score'],'absolute_error':error})
                if key=='raw':raw[arm].append(value)
        log('reproduced_matched_seed',seed=seed)
    raw_mean={a:float(np.mean(v)) for a,v in raw.items()}
    gains={a:(raw_mean[a]-raw_mean['MARKET_JEPA'])/raw_mean[a] for a in ('SUP','FIXED')}
    assert abs(gains['SUP']-(-.0074))<.00005,gains
    assert abs(gains['FIXED']-.0009)<.00005,gains
    annual_daily={v:[] for v in ('JEPA_ORIGINAL','JEPA_COMBINED','PCA_SOURCE_ONLY')}
    annual_records=[]
    for year in (2024,2025,2026):
        fold=f'annual_{year}';base=ANNUAL/'folds'/fold
        data=load_data(base/'data/development');ids=np.flatnonzero(data['role']=='issuer_holdout');d=subset(data,ids)
        ref=read(base/'target_normalization.json')['crps_reference']
        old=load_parameters(base/'assessment/MARKET_JEPA/development_predictions.npz',ids,False)
        new=load_parameters(QUALIFIED/'source_replay'/fold/'MARKET_JEPA/development.npz',ids,False)
        pca=load_parameters(QUALIFIED/'source_replay'/fold/'PCA_RIDGE/development.npz',ids,False)
        original=read(base/'assessment/MARKET_JEPA/calibration.json')['scale_multipliers']
        hy=read(QUALIFIED/'calibration'/fold/'HYBRID_SOURCE.json')
        pc=read(QUALIFIED/'calibration'/fold/'PCA_SOURCE.json')
        variants={'JEPA_ORIGINAL':scaled(old,original),
                  'JEPA_COMBINED':scaled(recenter(new,pca,hy['alpha']),hy['scale_multipliers']),
                  'PCA_SOURCE_ONLY':scaled(pca,pc['scale_multipliers'])}
        expected=read(QUALIFIED/'FORECAST_RESULTS.json')['folds'][fold]['scores']
        for key,p in variants.items():
            value,daily,_=score_daily(d,p,ref)
            error=abs(value-expected[key]['issuer_holdout']['forecast_score']);worst=max(worst,error)
            assert error<2e-7,(fold,key,error)
            annual_daily[key].append(daily)
            annual_records.append({'study':'annual','fold':fold,'variant':key,'score':value,'absolute_error':error})
        log('reproduced_annual',fold=fold)
    annual_pooled={key:float(np.nanmean(np.concatenate(v),axis=0).mean()) for key,v in annual_daily.items()}
    expected={'JEPA_ORIGINAL':1.193762,'JEPA_COMBINED':1.157714,'PCA_SOURCE_ONLY':1.160813}
    assert all(abs(annual_pooled[k]-v)<.0000005 for k,v in expected.items()),annual_pooled
    result={'study':'historical reproduction','matched':records,'annual':annual_records,'worst_absolute_error':worst,
            'matched_raw_mean_scores':raw_mean,'matched_raw_relative_gains':gains,'annual_pooled_scores':annual_pooled,
            'precision':'raw archived weights; E21 legacy clip [1e-5,3] and float32 scale cast; float64 scoring',
            'passed':True}
    save(OUT/'reproduction.json',result);log('reproduction_pass',annual=annual_pooled,matched_gains=gains)
    return result

def matched():
    sessions=source_sessions();cal=load_data(E21/'data/calibrate');data=load_data(E21/'data/development')
    ids=np.flatnonzero(data['role']=='fit');dev=subset(data,ids)
    dates=sessions[np.unique(dev['issue'])];reference=read(E21/'target_normalization.json')['crps_reference']
    pc_cal=load_parameters(E21/'predictions/PCA_RIDGE_2/calibrate.npz')
    pc_dev=load_parameters(E21/'predictions/PCA_RIDGE_2/development.npz',ids)
    center_cal=moments(pc_cal)[0];center_dev=moments(pc_dev)[0]
    pk,pk_records=spread_factors(cal,pc_cal,center_cal)
    pca_common=exchange_spread(center_dev,pc_dev,pc_dev,pk)
    pca_score,pca_daily,pca_horizon=score_daily(dev,pca_common,reference)
    arrays={};calibration=[];seed_reports=[]
    for seed in SEEDS:
        dev_parameters={};spread_k={};seed_results={}
        for arm in ('SUP','FIXED','MARKET_JEPA'):
            ca=load_parameters(e21_path(arm,seed,'calibrate'))
            p=load_parameters(e21_path(arm,seed,'development'),ids);dev_parameters[arm]=p
            k,records=spread_factors(cal,ca,center_cal);spread_k[arm]=k
            alpha,alpha_records=fit_mean(cal,ca,pc_cal)
            k0,k0_records=fit_scale(cal,ca)
            k1,k1_records=fit_scale(cal,recenter(ca,pc_cal,alpha))
            calibration.append({'study':'E21','seed':seed,'arm':arm,'common_center_spread_fit':records,
                'mean_alpha':alpha,'scale_at_original_center':k0,'scale_after_mean_shift':k1,
                'mean_records':alpha_records,'scale0_records':k0_records,'scale1_records':k1_records})
            variants={'raw':p,'scale_only':scaled(p,k0),'mean_only':recenter(p,pc_dev,alpha),
                      'both':scaled(recenter(p,pc_dev,alpha),k1)}
            name=INV['E21']['native_prediction_directories'][arm][str(seed)]
            legacy=load_parameters(e21_path(arm,seed,'development'),ids,False)
            oldk=np.asarray(read(E21/'scores'/name/'calibration.json')['scale_multipliers'])
            variants['historical_native_calibrated']=tuple(np.asarray(x,float) for x in
                (legacy[0],legacy[1],np.clip(legacy[2]*oldk[None,:,None],1e-5,3).astype(np.float32)))
            for variant,pars in variants.items():
                value,daily,hmetrics=score_daily(dev,pars,reference)
                key=arm+'__'+variant;arrays.setdefault(key,[]).append(daily)
                seed_results[key]={'score':value,'horizons':hmetrics}
            del ca,legacy;gc.collect()
        s=dev_parameters['SUP'];j=dev_parameters['MARKET_JEPA'];f=dev_parameters['FIXED']
        cells={'SS':exchange_spread(center_dev,s,s,spread_k['SUP']),
               'SJ':exchange_spread(center_dev,s,j,spread_k['SUP']),
               'JS':exchange_spread(center_dev,j,s,spread_k['MARKET_JEPA']),
               'JJ':exchange_spread(center_dev,j,j,spread_k['MARKET_JEPA']),
               'FF':exchange_spread(center_dev,f,f,spread_k['FIXED'])}
        for key,pars in cells.items():
            mean,variance=moments(pars)
            donor=s if key[0]=='S' else (j if key[0]=='J' else f)
            factors=spread_k['SUP' if key[0]=='S' else ('MARKET_JEPA' if key[0]=='J' else 'FIXED')]
            np.testing.assert_allclose(mean,center_dev,atol=1e-12,rtol=1e-12)
            np.testing.assert_allclose(variance,moments(donor)[1]*factors[None,:]**2,atol=1e-12,rtol=1e-12)
            value,daily,hmetrics=score_daily(dev,pars,reference)
            arrays.setdefault('swap__'+key,[]).append(daily)
            seed_results['swap__'+key]={'score':value,'horizons':hmetrics}
        arrays.setdefault('swap__PP',[]).append(pca_daily)
        seed_reports.append({'seed':seed,'study':'E21','role':'fit','fold':'development','results':seed_results})
        log('matched_seed_complete',seed=seed,common_mean_scores={k:v['score'] for k,v in seed_results.items() if k.startswith('swap__')})
        save(OUT/'matched_calibration_progress.json',calibration)
        del dev_parameters,cells;gc.collect()
    arrays={k:np.stack(v) for k,v in arrays.items()}
    assert [np.isfinite(arrays['swap__JJ'][0,:,j]).sum() for j in range(3)]==[915,911,896]
    np.savez_compressed(OUT/'matched_date_losses.npz',sessions=dates,**arrays)
    swaps={};corrected={}
    points={k:float(np.nanmean(a,axis=(0,1)).mean()) for k,a in arrays.items()}
    for block in (21,63,126):
        draws=bootstrap_scores(arrays,dates,block,161166)
        spread=((draws['swap__SS']-draws['swap__JS'])+(draws['swap__SJ']-draws['swap__JJ']))/2
        shape=((draws['swap__SS']-draws['swap__SJ'])+(draws['swap__JS']-draws['swap__JJ']))/2
        sp=((points['swap__SS']-points['swap__JS'])+(points['swap__SJ']-points['swap__JJ']))/2
        sh=((points['swap__SS']-points['swap__SJ'])+(points['swap__JS']-points['swap__JJ']))/2
        np.testing.assert_allclose(sp+sh,points['swap__SS']-points['swap__JJ'],atol=1e-14)
        np.testing.assert_allclose(spread+shape,draws['swap__SS']-draws['swap__JJ'],atol=1e-14)
        swaps[str(block)]={'JEPA_vs_SUP':contrast(arrays,draws,'swap__JJ','swap__SS',primary=True),
            'JEPA_vs_FIXED':contrast(arrays,draws,'swap__JJ','swap__FF',primary=True),
            'JEPA_vs_PCA':contrast(arrays,draws,'swap__JJ','swap__PP'),
            'spread_credit':estimate(sp,spread),'shape_credit':estimate(sh,shape),
            'credit_closure_max_absolute_error':float(np.max(np.abs(spread+shape-(draws['swap__SS']-draws['swap__JJ']))))}
        c={}
        for control in ('SUP','FIXED'):
            c['corrected_JEPA_vs_'+control]=contrast(arrays,draws,'MARKET_JEPA__both',control+'__both')
            jd=draws['MARKET_JEPA__raw']-draws['MARKET_JEPA__both'];cd=draws[control+'__raw']-draws[control+'__both']
            pt=(points['MARKET_JEPA__raw']-points['MARKET_JEPA__both'])-(points[control+'__raw']-points[control+'__both'])
            c['correction_benefit_JEPA_minus_'+control]=estimate(pt,jd-cd)
        for arm in ('SUP','FIXED','MARKET_JEPA'):
            c[arm+'_repair_gain']=contrast(arrays,draws,arm+'__both',arm+'__raw')
        corrected[str(block)]=c
        log('matched_bootstrap_complete',block=block)
    common={'study':'E21 common-center uncertainty','role':'fit','fold':'development','horizons':HORIZONS,
       'seed_treatment':'five paired training seeds; average scores, not forecasts','units':'fit-normalized CRPS; equal dates within horizon, equal horizons',
       'dates_per_horizon':[915,911,896],'point_scores':{k:v for k,v in points.items() if k.startswith('swap__')},
       'comparisons':swaps,'PCA_common_center_calibration':pk_records,'PCA_horizon_metrics':pca_horizon,
       'material_objective_advantage':all(swaps['63'][k]['material_1pct_and_positive_adjusted_lower'] for k in ('JEPA_vs_SUP','JEPA_vs_FIXED'))}
    save(OUT/'spread_shape_swaps.json',common)
    save(OUT/'matched_objectives.json',{'study':'E21 equal opportunity six-scalar correction','role':'fit','fold':'development',
         'horizons':HORIZONS,'point_scores':points,'comparisons':corrected,'calibration':calibration,'per_seed':seed_reports,
         'units':'normalized CRPS; losses averaged over seeds, dates and horizons','bootstrap_draws':5000,
         'new_scale_convention':'bounded linear multiplier NLL optimum, no legacy clipping/cast; common across arms',
         'historical_calibrated_convention':'archived multiplier, clip [1e-5,3], float32 cast; separately labeled'})
    return common

def tune_intervals():
    sessions=source_sessions();data=load_data(E21/'data/calibrate')
    jepa=load_parameters(e21_path('MARKET_JEPA',161165,'calibrate'))
    pca=load_parameters(E21/'predictions/PCA_RIDGE_2/calibrate.npz')
    cutoff=int(np.searchsorted(sessions,'2020-06-30',side='right')-1)
    fitmask=np.asarray(data['target_mask']).copy()
    for j,h in enumerate(HORIZONS):fitmask[:,j]&=(data['role']=='fit')&(data['issue']+h<=cutoff)
    lawful={**data,'target_mask':fitmask}
    alpha,_=fit_mean(lawful,jepa,pca);k,_=fit_scale(lawful,recenter(jepa,pca,alpha))
    pars=scaled(recenter(jepa,pca,alpha),k)
    h20=tuple(p[:,2,:] for p in pars)
    a0,a0_record=static_alpha(lawful,h20)
    ids=np.flatnonzero((sessions[data['issue']]>'2020-06-30')&(sessions[data['issue']]<'2021-01-01'))
    replay=subset(data,ids);pr=tuple(p[ids] for p in h20);candidates=[]
    for gamma in (0,.005,.02,.05):
        report,_,receipt=run_intervals(replay,pr,sessions,a0,gamma,('issuer_validation',),
                                       OUT/'interval_tuning'/('gamma_'+str(gamma)))
        candidates.append({'gamma':gamma,'validation':report['issuer_validation']['adaptive'],'receipt':receipt})
    chosen=min(candidates,key=lambda v:(v['validation']['interval_score80_log_return'],v['gamma']))
    result={'study':'2020 interval step selection','model':'E21 MARKET_JEPA 161165 with PCA_RIDGE_2',
      'calibration_cutoff':'2020-06-30','calibration_roles':['fit'],'selection_role':'issuer_validation',
      'pseudo_hybrid_alpha':alpha,'pseudo_hybrid_component_scale':k,'static_level_fit':a0_record,
      'H1_matured_fit_origin_dates':int(len(np.unique(data['issue'][fitmask[:,2]]))),
      'H2_validation_origin_dates':int(len(np.unique(replay['issue'][(replay['role']=='issuer_validation')&replay['target_mask'][:,2]]))),
      'candidates':candidates,'selected_gamma':chosen['gamma'],'no_annual_outcomes_used_for_selection':True,
      'initial_queue':'empty on first July issue; no intervals fabricated for June origins'}
    assert result['H1_matured_fit_origin_dates']==105 and result['H2_validation_origin_dates']==108,result
    save(OUT/'interval_step_selection.json',result);log('interval_gamma_selected',gamma=chosen['gamma'])
    return result

def annual(gamma):
    sessions=source_sessions(True);all_daily={};annual_records={};all_horizons={};interval_daily_store={};interval_records={}
    all_dates=[]
    for year in (2024,2025,2026):
        fold=f'annual_{year}';base=ANNUAL/'folds'/fold;cal=load_data(base/'data/calibrate');data=load_data(base/'data/development')
        hold=np.flatnonzero(data['role']=='issuer_holdout');dev=subset(data,hold);ref=read(base/'target_normalization.json')['crps_reference']
        jepa=load_parameters(QUALIFIED/'source_replay'/fold/'MARKET_JEPA/development.npz')
        pca=load_parameters(QUALIFIED/'source_replay'/fold/'PCA_RIDGE/development.npz')
        old=load_parameters(base/'assessment/MARKET_JEPA/development_predictions.npz',hold)
        hy=read(QUALIFIED/'calibration'/fold/'HYBRID_SOURCE.json');js=read(QUALIFIED/'calibration'/fold/'JEPA_SOURCE.json')
        pc=read(QUALIFIED/'calibration'/fold/'PCA_SOURCE.json')
        k0=js['scale_multipliers'];k1=hy['scale_multipliers'];alpha=hy['alpha'];raw=tuple(p[hold] for p in jepa);pd=tuple(p[hold] for p in pca)
        shifted=recenter(raw,pd,alpha)
        combined_full=scaled(recenter(jepa,pca,alpha),k1)
        variants={'JEPA_ORIGINAL':scaled(old,read(base/'assessment/MARKET_JEPA/calibration.json')['scale_multipliers']),
            'O_1':raw,'O_k0':scaled(raw,k0),'O_k1':scaled(raw,k1),'M_1':shifted,
            'M_k0':scaled(shifted,k0),'M_k1':scaled(shifted,k1),'PCA_SOURCE':scaled(pd,pc['scale_multipliers'])}
        variants['O_k0_Gaussian']=gaussian(variants['O_k0']);variants['M_k1_Gaussian']=gaussian(variants['M_k1'])
        scores={};horizons={}
        for name,pars in variants.items():
            value,daily,hmetrics=score_daily(dev,pars,ref,True)
            scores[name]=value;horizons[name]=hmetrics
            all_daily.setdefault(name,[]).append(daily)
        all_horizons[fold]=horizons
        bridge=[scores['JEPA_ORIGINAL']-scores['O_k0'],scores['O_k0']-scores['M_k0'],scores['M_k0']-scores['M_k1']]
        assert abs(sum(bridge)-(scores['JEPA_ORIGINAL']-scores['M_k1']))<1e-13
        special=None
        if year==2024:
            assert np.array_equal(np.asarray(alpha),np.zeros(3))
            np.testing.assert_allclose(moments(variants['M_k1'])[0],moments(variants['PCA_SOURCE'])[0],atol=1e-12,rtol=1e-12)
            varcredit=scores['PCA_SOURCE']-scores['M_k1_Gaussian'];shapecredit=scores['M_k1_Gaussian']-scores['M_k1']
            assert abs(varcredit+shapecredit-(scores['PCA_SOURCE']-scores['M_k1']))<1e-13
            special={'variance_credit':varcredit,'shape_credit':shapecredit,'PCA_minus_hybrid':scores['PCA_SOURCE']-scores['M_k1'],
                     'all_horizons_exactly_common_center':True,'scope':'preidentified single-year diagnostic'}
        annual_records[fold]={'study':'annual qualified-source six-cell attribution','role':'issuer_holdout','fold':fold,
           'horizons':HORIZONS,'seed_treatment':'one frozen annual neural seed 161165','scores':scores,
           'alpha':alpha,'k0':k0,'k1':k1,'bridge_order':['source plus original-center calibration','location at fixed k0','component-width recalibration at shifted mean'],
           'bridge_absolute':bridge,'bridge_additive_percent_original_denominator':100*np.array(bridge)/scores['JEPA_ORIGINAL'],
           'shape_variance_2024':special,'units':'fit-normalized CRPS, equal issue dates and horizons'}
        # Lawful fit-only PIT interval level; no issuer-holdout label participates.
        cj=load_parameters(QUALIFIED/'source_replay'/fold/'MARKET_JEPA/calibrate.npz')
        cp=load_parameters(QUALIFIED/'source_replay'/fold/'PCA_RIDGE/calibrate.npz')
        cal_combined=scaled(recenter(cj,cp,alpha),k1)
        a0,a0_record=static_alpha(cal,tuple(x[:,2,:] for x in cal_combined))
        report,daily,receipt=run_intervals(data,tuple(x[:,2,:] for x in combined_full),sessions,a0,gamma,
                                          ('issuer_holdout','fit'),OUT/'intervals'/fold)
        interval_records[fold]={'study':'annual delayed cross-issuer interval adaptation','fold':fold,'horizon':20,
            'units':'comparable-capital log return; proper nominal-80-percent interval score','static_level_fit':a0_record,
            'roles':report,'receipt':receipt}
        for kind,values in daily['issuer_holdout'].items():
            for key,v in values.items():interval_daily_store.setdefault(kind+'__'+key,[]).append(v)
        all_dates.append(sessions[np.unique(data['issue'])])
        save(OUT/'annual_progress.json',annual_records)
        log('annual_attribution_and_intervals_complete',fold=fold,original=scores['JEPA_ORIGINAL'],hybrid=scores['M_k1'],bridge=bridge)
        del jepa,pca,variants,combined_full,cj,cp,cal_combined;gc.collect()
    dates=np.concatenate(all_dates);arrays={k:np.concatenate(v)[None] for k,v in all_daily.items()}
    assert [np.isfinite(arrays['M_k1'][0,:,j]).sum() for j in range(3)]==[663,651,606]
    np.savez_compressed(OUT/'annual_date_losses.npz',sessions=dates,**arrays)
    interval_arrays={k:np.concatenate(v)[None,:,None] for k,v in interval_daily_store.items()}
    np.savez_compressed(OUT/'interval_date_metrics.npz',sessions=dates,**interval_arrays)
    pooled={k:float(np.nanmean(v,axis=(0,1)).mean()) for k,v in arrays.items()};bridge_intervals={};interval_uncertainty={}
    for block in (21,63,126):
        draws=bootstrap_scores(arrays,dates,block,171180)
        stages=[('source_and_original_center_scale','JEPA_ORIGINAL','O_k0'),('mean_at_fixed_scale','O_k0','M_k0'),('scale_after_mean','M_k0','M_k1')]
        bridge_intervals[str(block)]={label:estimate(pooled[a]-pooled[b],draws[a]-draws[b]) for label,a,b in stages}
        bridge_intervals[str(block)]['combined_vs_original']=contrast(arrays,draws,'M_k1','JEPA_ORIGINAL')
        bridge_intervals[str(block)]['combined_vs_PCA']=contrast(arrays,draws,'M_k1','PCA_SOURCE')
        for name in ('O_k0','M_k1'):
            bridge_intervals[str(block)][name+'_mixture_vs_Gaussian']=contrast(arrays,draws,name,name+'_Gaussian')
        iv=bootstrap_scores(interval_arrays,dates,block,171180)
        interval_uncertainty[str(block)]={}
        for control in ('central','static'):
            a='adaptive__interval_score80_log_return';b=control+'__interval_score80_log_return'
            interval_uncertainty[str(block)]['adaptive_vs_'+control]=contrast(interval_arrays,iv,a,b,units='log-return interval-score units')
        log('annual_bootstrap_complete',block=block)
    bridge=[pooled['JEPA_ORIGINAL']-pooled['O_k0'],pooled['O_k0']-pooled['M_k0'],pooled['M_k0']-pooled['M_k1']]
    assert abs(sum(bridge)-(pooled['JEPA_ORIGINAL']-pooled['M_k1']))<1e-14
    annual_result={'study':'annual location, component scale and distribution shape','role':'issuer_holdout',
        'folds':annual_records,'pooled_scores':pooled,'pooled_bridge_absolute':bridge,
        'pooled_bridge_additive_percent_original_denominator':100*np.array(bridge)/pooled['JEPA_ORIGINAL'],
        'comparisons':bridge_intervals,'dates_per_horizon':[663,651,606],'seed_treatment':'calendar uncertainty only; one annual seed',
        'units':'fit-normalized CRPS','replication_precision':'new float64 normalized-law geometry agrees with legacy reproduction to displayed precision'}
    pooled_iv={kind:{metric:float(np.nanmean(interval_arrays[kind+'__'+metric]))
                     for metric in ('coverage','width_log_return','interval_score80_log_return')} for kind in ('central','static','adaptive')}
    helpful=abs(pooled_iv['adaptive']['coverage']-.8)<abs(pooled_iv['static']['coverage']-.8) and pooled_iv['adaptive']['interval_score80_log_return']<pooled_iv['static']['interval_score80_log_return']
    interval_result={'study':'annual delayed cross-issuer 20-session interval adaptation','horizon':20,'scoring_role':'issuer_holdout',
        'feedback_role':'fit','selected_gamma':gamma,'folds':interval_records,'pooled_metrics':pooled_iv,
        'comparisons':interval_uncertainty,'helpful_by_predeclared_point_rule':bool(helpful),
        'distribution_CRPS_NLL_unchanged':True,'coverage_guarantee_claimed':False,
        'seed_treatment':'calendar uncertainty only','units':'log-return interval widths and proper nominal-80-percent interval score'}
    save(OUT/'annual_attribution.json',annual_result);save(OUT/'adaptive_intervals.json',interval_result)
    save(OUT/'horizon_metrics.json',{'study':'annual issuer holdout','roles':['issuer_holdout'],'horizons':HORIZONS,
        'folds':all_horizons,'units':{'CRPS':'log return','NLL':'negative log density in log-return units',
        'MAE':'log return','coverage':'fraction','width':'log return','direction_Brier':'squared probability error','direction_accuracy':'fraction'}})
    return annual_result,interval_result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','reproduce','matched','annual'],default='all');args=parser.parse_args()
    start=time.perf_counter();log('start',phase=args.phase)
    if args.phase in ('all','reproduce'):preflight();reproduce()
    else:assert read(OUT/'reproduction.json')['passed']
    if args.phase in ('all','matched'):matched()
    if args.phase in ('all','annual'):
        tuning=tune_intervals();annual(tuning['selected_gamma'])
    log('computation_phase_complete',phase=args.phase,elapsed_seconds=time.perf_counter()-start)

if __name__=='__main__':main()
