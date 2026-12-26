"""Reporting/verification only; no training choices or score definitions live here."""
from __future__ import annotations
import csv
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'code'))
import numpy as np
from research.portfolio_dependence.core import CONFIG,read,save,sha,losses,Archive,panel,queries,project,simplex_opt
from research.portfolio_dependence.run import load_data,predict
CFG=read(CONFIG);OUT=ROOT/CFG['output'];HERE=Path(__file__).parent


def development_diagnostics():
    summary={}
    for phase in ['train','validation','diagnostic']:
        data=load_data(CFG,phase)
        A=data['A'][:,0] if phase=='train' else data['A']
        b=data['b'][:,0] if phase=='train' else data['b']
        d=data['d'][:,0] if phase=='train' else data['d']
        result={'dates':len(data['dates']),'first':str(data['dates'][0]),'last':str(data['dates'][-1]),'components':{}}
        for k,name in enumerate(['P0','P1','P2','historical']):
            v=A[:,:,k,k]-2*b[:,:,k]+d
            result['components'][name]={'spread':float(v[:,0].mean()),'basket':float(v[:,1].mean())}
        if phase!='train':
            orientations={k:[] for k in range(4)}
            ratios={0:[],1:[]}
            for date in data['dates']:
                e=np.load(OUT/'cache'/phase/date/'evaluated.npz')
                f=np.load(OUT/'cache'/phase/date/'forecast.npz')
                standard=f['z'].std(2)
                for family in [0,1]:
                    use=(e['family']==family)&e['good']
                    ratios[family].append((standard[:,use]/np.maximum(standard[0,use],.0001)).mean(1))
                for k in range(4):
                    v=e['A'][:,k,k]-2*e['b'][:,k]+e['d']
                    orientations[k].append([float(v[ori:64:2][e['good'][ori:64:2]].mean()) for ori in [0,1]])
            result['component_orientations']={name:np.asarray(orientations[k]).mean(0).tolist() for k,name in enumerate(['P0','P1','P2','historical'])}
            result['component_sigma_ratios_to_p0']={['spread','basket'][fam]:np.asarray(values).mean(0).tolist() for fam,values in ratios.items()}
        summary[phase]=result
    save(OUT/'development_diagnostics.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


def pooled_capacity():
    """Supplement the pretraining per-family upper bounds with one joint-date gate.

    This reporting correction uses fit/validation coefficients only. It changes
    neither a checkpoint nor a comparator nor a primary audit score.
    """
    result={}
    for phase in ['train','validation']:
        data=load_data(CFG,phase)
        A=data['A'][:,0] if phase=='train' else data['A'];b=data['b'][:,0] if phase=='train' else data['b'];d=data['d'][:,0] if phase=='train' else data['d']
        entry={}
        for k in [2,3]:
            p=np.stack([simplex_opt(ai.mean(0),bi.mean(0),k) for ai,bi in zip(A,b)])
            for family,label in enumerate(['spread','basket']):entry[f'{label}_{k}_mean']=float(losses(A[:,family,:k,:k],b[:,family,:k],d[:,family],p).mean())
            np.savez_compressed(OUT/f'pooled_oracle_{phase}_{k}.npz',dates=data['dates'],weights=p)
        result[phase]=entry
    save(OUT/'capacity_shared_across_families.json',{'at':datetime.now(timezone.utc).isoformat(),'results':result,
         'scope':'fit and validation only, computed during final reporting; one common weight per date across spread and basket queries',
         'original_capacity_file':'capacity_diagnostic.json contains pretraining family-specific upper bounds; those allow separate hindsight gates for each family',
         'affects_training_or_primary_decision':False})


def fresh_replays():
    replay=[]
    for phase in ['validation','audit']:
        folders=sorted((OUT/'cache'/phase).glob('*/forecast.npz'))
        for f in [folders[0],folders[-1]]:
            date=f.parent.name;a=Archive(CFG,cap=date);a.advance(int(np.searchsorted(a.dates,date)))
            role='issuer_validation' if phase=='validation' else 'issuer_holdout'
            pp=panel(a,role);ww,hh,nn=queries(pp,date,phase,CFG);zz=project(pp,ww);saved=np.load(f)
            np.testing.assert_array_equal(zz,saved['z']);np.testing.assert_array_equal(pp['features'],saved['features']);np.testing.assert_array_equal(hh,saved['hashes'])
            np.testing.assert_array_equal(np.quantile(zz[0],.1,axis=1),saved['c'])
            replay.append({'phase':phase,'date':date,'forecast_sha256':sha(f),'exact_projection_replay':True,'exact_holdings_replay':True,'exact_features_replay':True,'marginals_exact':True})
    save(OUT/'fresh_replays.json',{'design_sha256':sha(OUT/'DESIGN_FREEZE.json'),'replays':replay})
    print(json.dumps(replay,indent=2),flush=True)
    return replay


def verify_and_report():
    pooled_capacity()
    results=read(OUT/'RESULTS.json');definition=read(OUT/'models/definition.json')
    design=read(OUT/'DESIGN_FREEZE.json');model=read(OUT/'MODEL_FREEZE.json')
    metadata=read(ROOT/CFG['source']/'source.json')
    for path,value in design['files'].items():assert sha(ROOT/path)==value,path
    for path,value in model['files'].items():assert sha(OUT/path)==value,path
    protected=read(OUT/'protected_artifacts_before.json')
    for path,value in protected.items():assert sha(ROOT/path)==value,path
    # Complete receipt, hash-bank, chronological and missing-support verification.
    counts={};banks={};supports=[];overlap=[];betas=[];worst_exact_error=0.;receipt_count=0;clock_annotations=[]
    exchange=metadata['exchange_calendar'];next_exchange=dict(zip(exchange[:-1],exchange[1:]))
    for f in sorted((OUT/'cache').glob('*/*/ISSUE_RECEIPT.json')):
        r=read(f);folder=f.parent;phase=r['phase'];receipt_count+=1
        assert r['maximum_input_session']==r['date']
        assert len(set(r['canonical_ciks']))==len(r['canonical_ciks'])
        role_by_symbol=dict(zip(metadata['tickers'],metadata['issuer_split']))
        assert all(role_by_symbol[symbol]==r['role'] for symbol in r['eligible_symbols'])
        assert sha(folder/'forecast.npz')==r['forecast_file_sha256']
        ev=read(folder/'EVALUATION_RECEIPT.json')
        assert ev['issue_receipt_sha256']==sha(f)
        assert ev['evaluation_sha256']==sha(folder/'evaluated.npz')
        assert ev['maturity_session']>r['date']
        issue=datetime.fromisoformat(r['issue_utc'])
        local=issue.astimezone(ZoneInfo('America/New_York'));assert local.hour==18 and local.minute==0
        assert issue>datetime.fromisoformat(metadata['session_close_utc'][r['date']])
        assert issue<datetime.fromisoformat(metadata['session_close_utc'][ev['maturity_session']])
        if ev['maturity_session']!=next_exchange[r['date']]:
            assert ev['spreads_scored']==0 and ev['baskets_scored']==0
            clock_annotations.append({'issue':r['date'],'phase':phase,'recorded_next_archive_session':ev['maturity_session'],
                'correct_next_exchange_target':next_exchange[r['date']],'scored_queries':0,
                'status':'unscorable excluded-year gap; archive-next placeholder was not used as a return target'})
        if phase=='audit':assert r['model_freeze_sha256']==sha(OUT/'MODEL_FREEZE.json')
        if r['ranker_training_latest_year'] is not None:assert r['ranker_training_latest_year']<int(r['date'][:4])
        for h in r['holdings_hashes']:
            assert h not in banks or banks[h]==phase
            banks[h]=phase
        c=counts.setdefault(phase,{'issued_dates':0,'spreads_issued':0,'baskets_issued':0,'spreads_scored':0,'baskets_scored':0,'missing_leg_queries':0,'eligible_min':10**9,'eligible_max':0})
        c['issued_dates']+=1
        for key in ['spreads_issued','baskets_issued','spreads_scored','baskets_scored']:c[key]+=ev[key]
        c['missing_leg_queries']+=ev['unsafe_or_missing_leg_queries']
        c['eligible_min']=min(c['eligible_min'],len(r['eligible_symbols']));c['eligible_max']=max(c['eligible_max'],len(r['eligible_symbols']))
        if phase=='audit':supports.append(r['support'])
        # Sample reproducibility and primary score calculations on saved scenarios.
        if receipt_count%89==0 and phase!='train':
            from research.portfolio_dependence.core import weighted_crps
            ff=np.load(folder/'forecast.npz');ee=np.load(folder/'evaluated.npz')
            p=np.array([.13,.27,.41,.19])
            for q in np.flatnonzero(ee['good'])[:3]:
                actual=weighted_crps(ff['z'][:,q],np.repeat(p/1024,1024),float(ee['y'][q]),float(ff['c'][q]),float(ff['s'][q]))
                cached=float(losses(ee['A'][q],ee['b'][q],ee['d'][q],p));worst_exact_error=max(worst_exact_error,abs(actual-cached))
        if phase=='train':
            ff=np.load(folder/'forecast.npz')
            overlap.append(len(set(ff['selected'][0,:32])&set(ff['selected'][1,:32]))/2)
        if phase=='audit':
            ff=np.load(folder/'forecast.npz');betas.extend(np.abs(ff['beta'][:64]).tolist())
            expected=predict(definition,ff['features'][None],False)
            for name,p0 in zip(ff['gate_names'],ff['gate_weights']):np.testing.assert_allclose(p0,expected[str(name)][0],atol=0,rtol=0)
    assert worst_exact_error<1e-10
    save(OUT/'unscorable_gap_clock_annotations.json',clock_annotations)
    if (OUT/'fresh_replays.json').exists():
        rr=read(OUT/'fresh_replays.json');assert rr['design_sha256']==sha(OUT/'DESIGN_FREEZE.json');replay=rr['replays']
        for r in replay:assert r['forecast_sha256']==sha(OUT/'cache'/r['phase']/r['date']/'forecast.npz')
    else:replay=fresh_replays()
    support_summary={
        'donor_counts_mean':[float(np.mean([s['conditional'][k]['donors'] for s in supports])) for k in range(3)],
        'effective_sampled_mean':[float(np.mean([s['conditional'][k]['effective_sampled'] for s in supports])) for k in range(3)],
        'missing_rank_fraction_mean':[float(np.mean([s['conditional'][k]['missing_fraction'] for s in supports])) for k in range(3)],
        'component_p0_copy_dates':[sum(s['conditional'][k]['copy_p0'] for s in supports) for k in range(3)],
        'mean_fall_dispersion_donor_overlap':float(np.mean([s['donor_overlap'] for s in supports])),
        'mean_factor_imputation_fraction':float(np.mean([s['factor_imputed_fraction'] for s in supports])),
        'exposure_fallback_name_dates':sum(s['exposure_fallback_names'] for s in supports),
        'beta_abs_median':float(np.median(betas)),'beta_abs_p95':float(np.quantile(betas,.95)),
        'mean_shared_base_spreads_including_random_overlap':float(np.mean(overlap))}
    exclusions={}
    for phase in ['train','validation','diagnostic','audit']:
        reasons={}
        for f in (OUT/'exclusions'/phase).glob('*.json'):
            r=read(f);reasons[r['reason']]=reasons.get(r['reason'],0)+1
        exclusions[phase]=reasons
    verify={'at':datetime.now(timezone.utc).isoformat(),'receipts_verified':receipt_count,'unique_signed_holdings':len(banks),'cross_bank_disjoint':True,
            'frozen_design_and_model_hashes_valid':True,'protected_files_unchanged':len(protected),'max_independent_score_error':worst_exact_error,
            'counts':counts,'issue_exclusions':exclusions,'audit_support':support_summary,'fresh_scenario_replays':replay,'unscorable_gap_clock_annotations':clock_annotations,'note':'This verifies the new campaign; historical WORLDLINE experiments were not rerun.'}
    save(OUT/'verification.json',verify)
    with (OUT/'daily_losses.csv').open() as f:rows=list(csv.DictReader(f))
    # Summary table: average paired-seed losses, never an averaged-CDF ensemble.
    averages={}
    names=['P0','P1','P2','historical','constant','vol_linear','portable_linear','ordinary','challenger','permuted','context_ordinary','context_challenger']
    for phase in ['validation','diagnostic','audit']:
        for name in names:
            for family in ['spread','basket']:
                selected=[float(r['tail_loss']) for r in rows if r['phase']==phase and r['family']==family and (r['model']==name or r['model'] in [f'{name}_{s}' for s in CFG['seeds']])]
                if selected:averages[f'{phase}/{name}/{family}']=float(np.mean(selected))
    save(OUT/'score_summary.json',averages)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3.3),sharex=True)
    for ax,family in zip(axes,['spread','basket']):
        for j,control in enumerate(['classical','ordinary']):
            r=results['results'][f'{family}_vs_{control}'];ci=r['intervals_pct']['63'];g=r['gain_pct']
            ax.plot(ci,[j,j],color='#173d65',linewidth=2);ax.plot(g,j,'o',color='#173d65')
        ax.axvline(0,color='.5',linestyle='--',linewidth=1);ax.set_yticks([0,1],['Selected classical','Matched ordinary NN']);ax.invert_yaxis()
        ax.set_title('Hedge spreads' if family=='spread' else 'Long-only baskets');ax.set_xlabel('Tail-score gain (%)');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Failure-directed training: paired 63-session block intervals');fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(HERE/f'paired_gains.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    def fmt(key):
        r=results['results'][key];ci=r['intervals_pct']['63']
        return f"{r['gain_pct']:+.3f}% [{ci[0]:+.3f}, {ci[1]:+.3f}]"
    lines=['# Fixed-marginal portfolio-dependence experiment', '', '**Completed: 30 November 2026.**', '',
        'This experiment tests selection of training portfolios from earlier reference-model forecast errors. It does not test a new JEPA encoder or alter the deployed WORLDLINE model.', '',
        f"**Decision: {results['decision']}.**", '',
        '| Portable audit comparison | Gain and paired 95% interval |', '| --- | --- |',
        f"| Hedge spreads versus selected classical ({results['selected_classical']}) | {fmt('spread_vs_classical')} |",
        f"| Hedge spreads versus identical ordinary-query network | {fmt('spread_vs_ordinary')} |",
        f"| Baskets versus selected classical | {fmt('basket_vs_classical')} |",
        f"| Baskets versus identical ordinary-query network | {fmt('basket_vs_ordinary')} |", '',
        'Positive gain means smaller normalized left-tail CRPS. Intervals use 5,000 paired 63-session moving-block replicates with paired seeds resampled together. The number of portfolios and seeds does not multiply market-day support.', '',
        '## Locked spending gates', '', '| Gate | Result |', '| --- | --- |']
    for k,v in results['gates'].items():lines.append(f"| {k.replace('_',' ')} | {'PASS' if v else 'FAIL'} |")
    lines+=['', 'Historical replication proceeds only if every gate passes. A basket, context, favorable-seed or hindsight-oracle result cannot substitute for the portable hedge endpoint.', '',
        '## Interval sensitivity', '', '| Block length | Hedge gain versus classical: 95% interval | Hedge gain versus ordinary NN: 95% interval |', '| ---: | ---: | ---: |']
    for block in [21,63,126]:
        a=results['results']['spread_vs_classical']['intervals_pct'][str(block)];b=results['results']['spread_vs_ordinary']['intervals_pct'][str(block)]
        lines.append(f"| {block} sessions | [{a[0]:+.4f}, {a[1]:+.4f}]% | [{b[0]:+.4f}, {b[1]:+.4f}]% |")
    lines+=['', '## Secondary comparisons', '', '| Comparison | Gain and 63-session 95% interval |', '| --- | --- |',
        f"| Context challenger versus context ordinary, hedges | {fmt('spread_vs_context_ordinary')} |",
        f"| Context challenger versus selected classical, hedges | {fmt('spread_vs_context_classical')} |",
        f"| Portable challenger versus mean/variance-matched classical, hedges | {fmt('spread_vs_mv_matched')} |",
        f"| Context challenger versus context ordinary, baskets | {fmt('basket_vs_context_ordinary')} |",
        f"| Portable challenger versus mean/variance-matched classical, baskets | {fmt('basket_vs_mv_matched')} |", '',
        'The mean/variance-matched comparison rescales the classical **portfolio** distribution to the candidate’s projected moments. It changes the stock-law interpretation and is a secondary diagnostic, not the fixed-marginal primary endpoint.', '',
        '## Year and seed readouts', '', '| Audit year | Hedge gain versus classical | Hedge gain versus ordinary NN |', '| --- | ---: | ---: |']
    for year in ['2023','2024','2025','2026']:
        a=results['year_gains_pct'][f'spread_vs_classical_{year}'];b=results['year_gains_pct'][f'spread_vs_ordinary_{year}']
        lines.append(f"| {year} | {a:+.4f}% | {b:+.4f}% |")
    lines+=['', 'The 2023 series begins on 1 February after the segment and state warm-up; 2026 ends on 26 August. These are not four complete calendar years.', '',
        '| Seed | Hedge gain versus classical | Hedge gain versus ordinary NN |', '| ---: | ---: | ---: |']
    for j,seed in enumerate(CFG['seeds']):
        a=results['results']['spread_vs_classical']['seed_gains_pct'][j];b=results['results']['spread_vs_ordinary']['seed_gains_pct'][j]
        lines.append(f"| {seed} | {a:+.4f}% | {b:+.4f}% |")
    lines+=['',
        '## Design and support', '',
        'All competitors reorder the same 1,024 midpoint quantiles per stock. Following the brief, these common marginals use up to 252 past log returns standardized by their preceding EWMA volatility, rescaled by issue-time volatility and converted to simple returns. They are not outputs of the archived JEPA checkpoint. P0 is a four-factor Student-t rank copula; P1 resamples falling-market donor dates; P2 resamples high-dispersion dates. The additional classical historical-rank control uses all eligible donors. A mixture attaches probability mass to complete scenarios; it never averages scenario returns.', '',
        'Each of three paired seeds trains an ordinary and a failure-directed 16-unit network. Eight base spreads and all eight baskets are shared per date. The other eight base spreads are selected randomly or by an annual past-only ridge ranker. A within-date ranking-permutation control is confined to development data. The secondary US-context comparison gives both arms the qualified VIX term and credit channels with masks.', '',
        '2011–12 supplies ranker history; 2013–18 fits the gates. 2019 issuer-validation chooses checkpoints and the classical comparator. 2020 is a frozen diagnostic. The 2021 gap is excluded and every window resets; 2022 warms the audit. Holdout issuers are scored from January 2023 through August 2026. Eligibility uses only history at issue. All methods lose a query when any next-day leg is missing or unsafe.', '',
        '| Phase | Issued dates | Eligible names min–max | Missing/unsafe-leg queries |', '| --- | ---: | ---: | ---: |']
    for phase,c in counts.items():lines.append(f"| {phase} | {c['issued_dates']} | {c['eligible_min']}–{c['eligible_max']} | {c['missing_leg_queries']} |")
    lines+=['', 'Scored neural fitting dates exclude burn-in and year-end origins whose labels mature outside the fitting year. Selection and diagnostics also require in-year maturity. Exact issued/scored counts and reasons for issue abstention are in `verification.json`.', '',
        '| Audit rank component | Mean donors | Mean effective sampled donors | Copy-P0 dates | Missing donor-rank fraction |',
        '| --- | ---: | ---: | ---: | ---: |']
    for k,name in enumerate(['Falling market','High dispersion','All-donor historical']):
        lines.append(f"| {name} | {support_summary['donor_counts_mean'][k]:.1f} | {support_summary['effective_sampled_mean'][k]:.1f} | {support_summary['component_p0_copy_dates'][k]} | {support_summary['missing_rank_fraction_mean'][k]:.4f} |")
    lines+=['', 'A conditional library with fewer than 30 eligible donor days copies P0. The post-gap historical as-of roster also warms up before donor statistics become available. The missing-rank fraction includes whole-component copies. These declared fallbacks apply identically to every competing model.', '',
        '## Component and capacity diagnostics', '',
        'In validation, P1/P0 projected standard-deviation ratios averaged 0.970 for hedges and 1.015 for baskets. P2/P0 ratios averaged 0.912 and 1.134 respectively. The designated high-dispersion component widened the baskets but **narrowed** these hedges after marginal rank normalization. This is an observed property of this query family, not proof of its cause.', '',
        '## Calibration and co-loss diagnostics', '',
        'The following averages retain equal date weight. Conditional breach severity divides the average downside beyond the model’s own 10th percentile by its observed breach frequency. CRPS and severity are in percentage points of one-session portfolio simple return. Co-loss Brier uses the same 32 common stock pairs across every method.', '',
        '| Family | Model | CRPS (pp) | Own q10 breach (%) | Conditional breach severity (pp) | Co-loss Brier |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    with (OUT/'daily_secondary.csv').open() as f:secondary=list(csv.DictReader(f))
    for family in ['spread','basket']:
        for group in [results['selected_classical'],'ordinary','challenger','context_challenger']:
            rr=[r for r in secondary if r['family']==family and (r['model']==group or r['model'] in [f'{group}_{s}' for s in CFG['seeds']])]
            def av(k):return float(np.mean([float(r[k]) for r in rr]))
            lines.append(f"| {family} | {group} | {100*av('crps'):.5f} | {100*av('own_breach'):.3f} | {100*av('own_severity')/max(av('own_breach'),1e-15):.4f} | {av('coloss_brier'):.6f} |")
    lines+=['', 'Full common-threshold predicted/realized breach probabilities and expected/realized downside are retained in `daily_secondary.csv`; these are not replaced by selective tail-event-only averages.', '',
        '## Interpretation and limitations', '',
        'The pretraining capacity diagnostic optimized separate hindsight gates for each portfolio family. Those are optimistic per-family upper bounds. `capacity_shared_across_families.json` supplements them with a single hindsight weight vector per date across both families, calculated from fitting and validation coefficients during final reporting. This clarifies the oracle comparison without changing any trained weight, selected comparator, audit forecast or spending result.', '',
        'The panel is survivor-selected and uses the archive’s current-vintage comparable-capital prices and after-close availability assumptions. Ordinary dividends are excluded. Other WORLDLINE experiments have inspected this market era; this is exploratory development history, rather than a newly untouched financial sample. The study neither establishes economic identity migration nor identifies why a market moved. Fixed marginals isolate this dependence-learning comparison but do not establish that those marginals are optimal.', '',
        'The preflight preserved two stopped partial caches. V1 had an incomplete initial state window. V2’s perturbation test unnecessarily copied the full raw price array before overwriting future entries; no later value was inspected, scored or used for a choice. V3 requires complete portable-state warm-up and constructs the test from a historical prefix plus synthetic future constants. No neural model was fitted in those stopped versions.', '',
        'The unscored 31 December 2020 diagnostic receipt records the next available archive session across the excluded-year gap as a placeholder. Its actual next-exchange target is 4 January 2021 and was excluded; every query is unscorable. `unscorable_gap_clock_annotations.json` corrects that metadata interpretation without overwriting a sealed receipt or introducing an excluded-year return. It affects no fitted, selected or audit score.', '',
        '## Evidence and reproduction', '',
        f"Output namespace: `{CFG['output']}`. Code: `code/research/portfolio_dependence/`. Config: `{CONFIG.relative_to(ROOT)}`. Every issue has separate forecast/holding and maturity receipts. `DESIGN_FREEZE.json` seals the scientific code and source hashes; `MODEL_FREEZE.json` seals checkpoints and 2019 selection before audit evaluation.", '',
        '- `RESULTS.json`: primary/secondary gains, years, seeds, 21/63/126-session intervals, gates and paper path.',
        '- `daily_losses.csv` and `daily_secondary.csv`: paired date-level endpoint and diagnostics.',
        '- `capacity_diagnostic.json` and `development_diagnostics.json`: shared-date oracle and component/orientation controls.',
        '- `models/`: exact checkpoint parameters, scaling, training traces and oracle solutions.',
        '- `cache/`: issued signed holdings, component forecasts, thresholds, frozen audit weights, outcomes and exact quadratic scores.',
        '- `verification.json`: hash/order/bank checks, support losses, donor diagnostics and unchanged existing deliverables.',
        '- `EVALUATION_RUNTIME_ADAPTER.json`: read-cache equivalence check and hash of the I/O-only adapter used to execute the unchanged frozen evaluator efficiently.',
        '', '![Paired score-gain intervals](paired_gains.png)', '',
        'The existing report, recentering manuscript, dashboard and production model weights remain unchanged. No submission or deployment was performed.', '']
    (HERE/'README.md').write_text('\n'.join(lines))
    # Retain supplementary controls when regenerating a completed report.
    if (OUT/'negative_control_summary.json').exists():
        metrics=read(OUT/'negative_control_summary.json')['metrics']
        extra=['## Ranking-permutation negative control','','Fitting evaluates all arms on the same ordinary-budget portfolios (in-sample); validation uses the separate 2019 exam.','','| Arm | Fitting common-query hedge loss | Validation hedge loss |','| --- | ---: | ---: |']
        for group in ['ordinary','challenger','permuted']:
            extra.append(f"| {group} | {metrics['fit_common_ordinary_queries/'+group]:.8f} | {metrics['validation_exam/'+group]:.8f} |")
        extra+=['','## Shared-gate hindsight capacity','','One hindsight gate per date minimizes the balanced spread-plus-basket objective. This is not a predictive forecast.','','| Split / family | Two components | Three components | Three-versus-two gain |','| --- | ---: | ---: | ---: |']
        for phase,values in read(OUT/'capacity_shared_across_families.json')['results'].items():
            for family in ['spread','basket']:
                a,b=values[family+'_2_mean'],values[family+'_3_mean'];extra.append(f'| {phase} / {family} | {a:.8f} | {b:.8f} | {100*(1-b/a):+.3f}% |')
        body=(HERE/'README.md').read_text();(HERE/'README.md').write_text(body.replace('## Interpretation and limitations','\n'.join(extra)+'\n\n## Interpretation and limitations'))
    print(json.dumps({'verification':verify,'report':str(HERE/'README.md')},indent=2),flush=True)


if __name__=='__main__':
    if '--development' in sys.argv:development_diagnostics()
    elif '--replay' in sys.argv:fresh_replays()
    else:verify_and_report()
