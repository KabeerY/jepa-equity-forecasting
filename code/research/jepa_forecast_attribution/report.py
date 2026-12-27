"""Generate scientific result summaries and vector figures."""
from __future__ import annotations
import csv
import shutil
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *

def pct(x):return f'{100*x:.3f}%'
def ci(x,key='CI95',percent=False):
    a,b=x[key];factor=100 if percent else 1
    digits=3 if percent else 6
    return f'[{factor*a:+.{digits}f}, {factor*b:+.{digits}f}]'+('%' if percent else '')

def make_figures(s,a,iv):
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    scores=s['point_scores'];comp=s['comparisons']['63']
    fig,axes=plt.subplots(1,2,figsize=(7.3,3.4),gridspec_kw={'width_ratios':[1.05,1.1]})
    mat=np.array([[scores['swap__SS'],scores['swap__SJ']],[scores['swap__JS'],scores['swap__JJ']]])
    axes[0].imshow(mat,cmap='Blues',vmin=mat.min()-.006,vmax=mat.max()+.006)
    for row in range(2):
        for col in range(2):axes[0].text(col,row,f'{mat[row,col]:.6f}',ha='center',va='center',color='black')
    axes[0].set_xticks([0,1],['SUP shape','JEPA shape']);axes[0].set_yticks([0,1],['SUP spread','JEPA spread'])
    axes[0].set_title('(a) Common-mean normalized CRPS',fontsize=10)
    axes[0].text(.5,-.30,f"FIXED: {scores['swap__FF']:.6f}   PCA: {scores['swap__PP']:.6f}",
                 transform=axes[0].transAxes,ha='center',fontsize=8)
    for row,(key,label,color) in enumerate([('spread_credit','Spread','#b04b43'),('shape_credit','Shape','#356c9b')]):
        v=comp[key];point=1000*v['point'];low,high=1000*np.array(v['CI95'])
        axes[1].errorbar(point,row,xerr=[[point-low],[high-point]],fmt='o',color=color,capsize=4)
    axes[1].axvline(0,color='.4',lw=.8,ls='--');axes[1].set_yticks([0,1],['Spread','Shape'])
    axes[1].set_ylim(-.65,1.65);axes[1].set_xlabel('SUP minus JEPA score credit × 1000')
    axes[1].set_title('(b) Symmetric attribution with 95% intervals',fontsize=10)
    axes[1].text(.5,-.30,'Positive favors JEPA; 63-session blocks and paired seeds',transform=axes[1].transAxes,ha='center',fontsize=7)
    fig.subplots_adjust(bottom=.28,wspace=.65,top=.88)
    fig.savefig(folder/'spread_shape_attribution.pdf',bbox_inches='tight');fig.savefig(folder/'spread_shape_attribution.png',dpi=220,bbox_inches='tight');plt.close(fig)
    p=a['pooled_scores'];keys=['JEPA_ORIGINAL','O_k0','M_k0','M_k1'];values=np.array([p[k] for k in keys])
    labels=['Original release','Qualified source\noriginal-center scale','Recenter\nkeep original scale','Recenter\nrefit component scale']
    fig,ax=plt.subplots(figsize=(7.0,3.6));ax.plot(np.arange(4),values,'o-',color='#356c9b',lw=1.6)
    for i,v in enumerate(values):ax.annotate(f'{v:.6f}',(i,v),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
    for i,delta in enumerate(a['pooled_bridge_absolute']):
        ax.annotate(f'Reduction {delta:+.6f}',(i+.5,(values[i]+values[i+1])/2),xytext=(0,-19),textcoords='offset points',ha='center',fontsize=8,bbox={'facecolor':'white','edgecolor':'none','pad':1})
    ax.set_xticks(np.arange(4),labels);ax.set_ylabel('Fit-normalized CRPS (lower is better)')
    ax.set_ylim(values.min()-.013,values.max()+.014);ax.grid(axis='y',alpha=.2)
    gain=(values[0]-values[-1])/values[0]
    ax.set_title(f'Annual issuer holdout: additive bridge to the {100*gain:.2f}% endpoint gain',fontsize=11)
    fig.tight_layout();fig.savefig(folder/'annual_score_bridge.pdf',bbox_inches='tight');fig.savefig(folder/'annual_score_bridge.png',dpi=220,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(7.3,2.7))
    methods=['central','static','adaptive'];labels=['Central','Static PIT','Adaptive']
    for ax,key,title in zip(axes,['coverage','width_log_return','interval_score80_log_return'],['Coverage (%)','Width (log return)','80% interval score']):
        vals=[iv['pooled_metrics'][m][key]*(100 if key=='coverage' else 1) for m in methods]
        ax.bar(np.arange(3),vals,color=['#8e9eaa','#507d9c','#b98a46'])
        ax.set_xticks(np.arange(3),labels,rotation=22);ax.set_title(title,fontsize=9)
        if key=='coverage':ax.axhline(80,color='black',ls='--',lw=.8);ax.set_ylim(0,100)
        for i,v in enumerate(vals):ax.annotate(f'{v:.2f}' if key=='coverage' else f'{v:.3f}',(i,v),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
        if key!='coverage':ax.set_ylim(0,max(vals)*1.2)
    fig.tight_layout();fig.savefig(folder/'interval_tradeoff.pdf',bbox_inches='tight');fig.savefig(folder/'interval_tradeoff.png',dpi=220,bbox_inches='tight');plt.close(fig)

def main():
    s=read(OUT/'spread_shape_swaps.json');m=read(OUT/'matched_objectives.json');a=read(OUT/'annual_attribution.json')
    iv=read(OUT/'adaptive_intervals.json');tuning=read(OUT/'interval_step_selection.json');v=read(OUT/'verification.json');r=read(OUT/'reproduction.json')
    assert v['passed']
    comp=s['comparisons']['63'];pc=a['pooled_scores'];mc=m['point_scores'];ip=iv['pooled_metrics']
    primary_rows=[]
    for key,label in [('JEPA_vs_SUP','SUP'),('JEPA_vs_FIXED','FIXED'),('JEPA_vs_PCA','PCA Gaussian')]:
        q=comp[key]['relative_gain'];primary_rows.append(f'| JEPA vs {label} | {pct(q["point"])} | {ci(q,percent=True)} | {ci(q,"CI97_5",True)} |')
    raw_rows=[]
    for arm,label in [('SUP','SUP'),('FIXED','FIXED'),('MARKET_JEPA','JEPA')]:
        raw_rows.append('| '+label+' | '+' | '.join(f'{mc[arm+"__"+key]:.6f}' for key in ['raw','historical_native_calibrated','scale_only','mean_only','both'])+' |')
    swap_table='\n'.join(f'| {key} | {s["point_scores"]["swap__"+key]:.6f} |' for key in ['SS','SJ','JS','JJ','FF','PP'])
    annual_rows=[]
    for fold,record in a['folds'].items():
        annual_rows.append('| '+fold.replace('annual_','')+(' partial' if fold.endswith('2026') else '')+' | '+' | '.join(f'{record["scores"][k]:.6f}' for k in ['O_1','O_k0','O_k1','M_1','M_k0','M_k1','PCA_SOURCE'])+' |')
    annual_rows.append('| Pooled | '+' | '.join(f'{pc[k]:.6f}' for k in ['O_1','O_k0','O_k1','M_1','M_k0','M_k1','PCA_SOURCE'])+' |')
    bridge_names=['Qualified source and its original-center scale','Move mean with k0 fixed','Refit component scale after mean shift']
    bridge_rows=[]
    for name,delta,pp,key in zip(bridge_names,a['pooled_bridge_absolute'],a['pooled_bridge_additive_percent_original_denominator'],['source_and_original_center_scale','mean_at_fixed_scale','scale_after_mean']):
        bridge_rows.append(f'| {name} | {delta:+.9f} | {pp:+.6f} | {ci(a["comparisons"]["63"][key])} |')
    ivrows='\n'.join(f'| {name} | {100*ip[key]["coverage"]:.3f}% | {ip[key]["width_log_return"]:.6f} | {ip[key]["interval_score80_log_return"]:.6f} |'
                        for key,name in [('central','Central 80%'),('static','Static past-adjusted'),('adaptive','Delayed adaptive')])
    tune_rows='\n'.join(f'| {x["gamma"]} | {100*x["validation"]["coverage"]:.3f}% | {x["validation"]["width_log_return"]:.6f} | {x["validation"]["interval_score80_log_return"]:.6f} |' for x in tuning['candidates'])
    yeariv=[]
    for fold,x in iv['folds'].items():
        for method,metrics in x['roles']['issuer_holdout'].items():
            yeariv.append(f'| {fold[-4:]} | {method} | {100*metrics["coverage"]:.3f}% | {metrics["width_log_return"]:.6f} | {metrics["interval_score80_log_return"]:.6f} |')
    shape=a['folds']['annual_2024']['shape_variance_2024']
    times=[json.loads(x) for x in (OUT/'timing_receipts.jsonl').read_text().splitlines()]
    phase_times={x['phase']:x['elapsed_seconds'] for x in times if x['stage']=='computation_phase_complete'}
    wall=(datetime.fromisoformat(max(x['at'] for x in times))-datetime.fromisoformat(min(x['at'] for x in times))).total_seconds()
    text=f'''# Frozen JEPA forecast attribution study

Completed 30 November 2026. This retrospective analysis evaluates saved forecasts without updating neural weights.

## Main findings

The prespecified common-mean uncertainty test does **not establish a material JEPA objective advantage**. JEPA's relative gains are {pct(comp['JEPA_vs_SUP']['relative_gain']['point'])} against SUP and {pct(comp['JEPA_vs_FIXED']['relative_gain']['point'])} against FIXED. Both adjusted intervals include zero, and their upper bounds are below the prespecified 1% material-gain threshold. This applies to these frozen models and this retrospective population; it is not an impossibility statement about JEPA.

The annual diagnosis is more precise than the original correction-package claim. The published 3.02% gain reproduces. In the source-first additive bridge, holding the original calibrated component scales fixed while moving the mean contributes **+{a['pooled_bridge_additive_percent_original_denominator'][1]:.3f} percentage points** of the original score. Source plus original-center calibration contributes {a['pooled_bridge_additive_percent_original_denominator'][0]:+.3f} points, and the subsequent component-scale refit contributes {a['pooled_bridge_additive_percent_original_denominator'][2]:+.3f} points. Those three terms sum to the 3.02% endpoint improvement. NLL-based scale fitting does not necessarily improve out-of-sample CRPS.

The selected delayed interval adaptation raises coverage from {100*ip['static']['coverage']:.2f}% to {100*ip['adaptive']['coverage']:.2f}% versus the static past-adjusted control, but increases width and makes proper interval score worse by {100*(ip['adaptive']['interval_score80_log_return']/ip['static']['interval_score80_log_return']-1):.2f}%. It fails the prespecified helpfulness rule. Coverage improvement alone is insufficient.


## Data and estimands

Forecast issue time is 18:00 America/New_York after the completed exchange session. Outcomes are comparable-capital **log returns** over 1, 5 and 20 subsequent archived exchange sessions. The common center is the archived PCA-ridge **mean log return** for that stock/date/horizon. Expected simple capital return is not held fixed by this construction; the proper scores here are evaluated in log-return units.

E21 supplies SUP, FIXED and MARKET_JEPA at five matched training seeds, 161161–161165, and the validation-selected PCA_RIDGE_2 reference. Calibration uses matured 2020 fit and issuer_validation outcomes. Scoring uses fit issuers in the later 2023–partial-2026 development period. Eligible dates are 915, 911 and 896 at the three horizons. Seeds are paired and **scores are averaged**, not forecast distributions. All 15 parents use the same archived role and horizon masks.

The annual study supplies a single frozen neural seed, 161165, refitted separately before each 2024, 2025 and partial-2026 fold. It uses each fold's prior July–December matured calibration and scores issuer_holdout. Pooled eligible dates are 663, 651 and 606. Its calendar uncertainty is separate from E21's paired seed/calendar uncertainty. The periods overlap and are not independent replications. The source is modern-vintage and the universe is survivor-selected; neither study is a pristine prospective test. The exclusion of numeric 2021 observations and all gap/maturity masks is retained.

For CRPS, issuer scores are averaged within each valid issue date, divided by the fold's fit-derived horizon reference, averaged over dates within each horizon, then equally averaged over the three horizons. Annual dates are pooled before horizon averaging. NLL, MAEs, widths and interval scores retain their stated log-return units.

## Reproduction gate

| Archived annual variant | Recomputed pooled normalized CRPS |
| --- | ---: |
| Original JEPA, already scale calibrated | {r['annual_pooled_scores']['JEPA_ORIGINAL']:.9f} |
| Combined hybrid | {r['annual_pooled_scores']['JEPA_COMBINED']:.9f} |
| Qualified-source PCA | {r['annual_pooled_scores']['PCA_SOURCE_ONLY']:.9f} |

The historical E21 raw gains reproduce as {pct(r['matched_raw_relative_gains']['SUP'])} against SUP and {pct(r['matched_raw_relative_gains']['FIXED'])} against FIXED. All raw and native-calibrated E21 seed scores were checked against their archived scorecards. The worst absolute replay error across the gates was {r['worst_absolute_error']:.3g}. Historical E21 clipping and float32 casts are retained for that reproduction. New geometric transformations use float64 and normalize only weight-sum error no larger than 5e-7.

## Primary common-mean spread and shape comparison

For an issued mixture, m = sum(w mu), v = sum(w [sigma² + (mu−m)²]) and s = sqrt(v). Its standardized shape has weights w, locations (mu−m)/s and widths sigma/s. A positive, horizon-specific total-spread factor k is fitted by date-balanced Gaussian NLL around the shared PCA mean p, with k clipped to [0.5,3]. The constructed law using spread from A and shape from B has locations p + k_A s_A (mu_B−m_B)/s_B and widths k_A s_A sigma_B/s_B. Every cell has mean p and A's calibrated total variance.

S denotes SUP, J denotes JEPA, F denotes FIXED and P denotes PCA. First letter supplies spread, second supplies standardized shape. Lower score is better.

| Cell | Pooled normalized CRPS |
| --- | ---: |
{swap_table}

| Contrast | Relative JEPA gain | Descriptive 95% interval | 97.5% interval |
| --- | ---: | --- | --- |
{chr(10).join(primary_rows)}

The SUP and FIXED 97.5% two-sided intervals implement Bonferroni for the **two prespecified primary comparisons**. PCA is a separate practical reference; its 97.5% interval is descriptive. Gain is (control−JEPA)/control. Intervals use 5,000 paired draws and 63-session moving calendar blocks within calendar years and continuous segments. The same five paired seed indices are resampled across arms and cells. The JSON files also preserve 21- and 126-session sensitivity intervals. The original eight-contrast rule still describes the earlier archived study; the new two-comparison family does not replace it retrospectively. Adjustment does not turn already-inspected development data into a pristine confirmatory test.

The symmetric spread credit is [(L_SS−L_JS)+(L_SJ−L_JJ)]/2. Shape credit is [(L_SS−L_SJ)+(L_JS−L_JJ)]/2. They sum to L_SS−L_JJ for the point estimate and every bootstrap draw.

| Credit in absolute normalized CRPS units | Estimate | 95% interval |
| --- | ---: | --- |
| Spread | {comp['spread_credit']['point']:+.9f} | {ci(comp['spread_credit'])} |
| Shape | {comp['shape_credit']['point']:+.9f} | {ci(comp['shape_credit'])} |
| Total SUP minus JEPA | {comp['JEPA_vs_SUP']['absolute_gain']['point']:+.9f} | {ci(comp['JEPA_vs_SUP']['absolute_gain'])} |

The point estimate credits a small favorable shape effect and a larger unfavorable spread effect; neither individual 95% interval excludes zero. These are symmetric score attributions of constructed forecast laws, not causal claims about hidden features or an economic teacher interpretation.

## Same six-scalar correction for every matched objective

Each parent gets three bounded CRPS mean weights toward PCA and three subsequent bounded component-width multipliers fitted by NLL, on identical lawful calibration roles. The new arms share the same linear multiplier convention. The historical native calibration is shown separately because it used log-scale optimization, clipping and a float32 cast.

| Objective | Raw | Historical native-calibrated | New scale-only | Genuine mean-only on raw | Mean plus scale |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(raw_rows)}

The corrected JEPA relative gains are {pct(m['comparisons']['63']['corrected_JEPA_vs_SUP']['relative_gain']['point'])} against corrected SUP, 95% interval {ci(m['comparisons']['63']['corrected_JEPA_vs_SUP']['relative_gain'],percent=True)}, and {pct(m['comparisons']['63']['corrected_JEPA_vs_FIXED']['relative_gain']['point'])} against corrected FIXED, interval {ci(m['comparisons']['63']['corrected_JEPA_vs_FIXED']['relative_gain'],percent=True)}. Neither contrast establishes an advantage. The paired difference in correction benefit, JEPA minus SUP, is {m['comparisons']['63']['correction_benefit_JEPA_minus_SUP']['point']:+.9f} normalized score units, interval {ci(m['comparisons']['63']['correction_benefit_JEPA_minus_SUP'])}. Against FIXED it is {m['comparisons']['63']['correction_benefit_JEPA_minus_FIXED']['point']:+.9f}, interval {ci(m['comparisons']['63']['correction_benefit_JEPA_minus_FIXED'])}. Those intervals also include zero. The raw-to-combined point improvements are shared head-repair results, not evidence that the learned JEPA objective earned a distinct benefit.

## Annual six-cell dissection on one qualified source

O is the original neural mean; M is the mean shifted by the archived three alpha weights toward PCA. Multiplier 1 means raw component widths. k0 is fitted at O, and k1 after shifting to M. Changing only component widths can also change standardized mixture shape; this is distinct from Section 1's total-spread operation.

| Fold | O,1 raw | O,k0 | O,k1 transplanted | M,1 raw mean-only | M,k0 | M,k1 hybrid | PCA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(annual_rows)}

The exact pooled bridge is original release {pc['JEPA_ORIGINAL']:.9f} → qualified source at its original-center calibration {pc['O_k0']:.9f} → shifted mean retaining k0 {pc['M_k0']:.9f} → combined hybrid {pc['M_k1']:.9f}.

| Ordered bridge term | Absolute score reduction | Additive percentage points using original denominator | 95% interval in score units |
| --- | ---: | ---: | --- |
{chr(10).join(bridge_rows)}

All three terms use the original release score as their percentage denominator. They sum exactly in the new normalized-law computation, which reproduces the original legacy scores to displayed precision. The attribution is **source first, then mean at fixed k0, then component scale**; a different order could redistribute interactions. M,k0 was a prespecified diagnostic, not a deployment choice selected on held-out outcomes.

For 2024, all archived alpha weights are exactly zero, so PCA and hybrid share every mean log-return prediction at all three horizons. The PCA minus hybrid difference is {shape['PCA_minus_hybrid']:+.9f}. Its variance contribution, PCA minus the hybrid's moment-matched Gaussian, is {shape['variance_credit']:+.9f}; its shape contribution, matched Gaussian minus mixture, is {shape['shape_credit']:+.9f}. The negative shape contribution means that mixture shape hurts CRPS in this particular year despite the overall hybrid gain. These terms close exactly. This is a preidentified single-year diagnostic and does not isolate mean effects in later years.

The complete 1/5/20-session CRPS, NLL, mean and median MAE, central 80% coverage and width, and direction Brier/accuracy for every principal annual variant—including both moment-matched Gaussians—are in `horizon_metrics.json` and `horizon_metrics.csv`. The source-matched original mixture and combined mixture both have Gaussian replacements at exactly their own mean and total variance. Aggregate mixture-versus-Gaussian intervals are in `annual_attribution.json`.

## Delayed interval adaptation

The underlying combined forecast CDF never changes. Only the two issued interval quantiles change. Gamma selection uses the E21 seed-161165 pseudo-hybrid, refitted on fit-issuer labels matured by 30 June 2020. July–December issuer_validation interval score selects among the four candidates. H1 has 105 matured fit-origin dates; H2 has 108 eligible validation-origin dates. The smallest gamma breaks ties. No annual outcome selects gamma.

| Gamma | H2 validation coverage | Width | Proper 80% interval score |
| --- | ---: | ---: | ---: |
{tune_rows}

Selected gamma is **{tuning['selected_gamma']}**. Each annual fold resets its state and starts with an empty queue. The initial level a0 is the fit-only, equal-date weighted 20th percentile of 2 min(F(y),1−F(y)) on matured prior calibration labels, clipped to [0.02,0.50]. At issue, the actual level is recorded. At the 20th subsequent archived exchange session, the original interval's fit-issuer miss fraction becomes usable. The update is a ← clip(a + gamma (0.20−miss),0.02,0.50), once per maturity date before the next 18:00 New York issuance. Empty cohorts do not update. Using 16:00 as an availability upper bound is conservative on half days; it is not asserted to be the exact half-day close.

| Annual issuer holdout, pooled | Coverage | Width in log-return units | Proper 80% interval score |
| --- | ---: | ---: | ---: |
{ivrows}

Against static past adjustment, adaptive minus static interval score is {ip['adaptive']['interval_score80_log_return']-ip['static']['interval_score80_log_return']:+.9f}. Equivalently, the score-reduction estimate is {iv['comparisons']['63']['adaptive_vs_static']['absolute_gain']['point']:+.9f}, 95% interval {ci(iv['comparisons']['63']['adaptive_vs_static']['absolute_gain'])}; positive reduction would favor adaptation. Coverage is closer to 80%, but width is {100*(ip['adaptive']['width_log_return']/ip['static']['width_log_return']-1):.2f}% greater and proper score is worse. The helpfulness rule therefore fails. Against the central interval, score is worse by {100*(ip['adaptive']['interval_score80_log_return']/ip['central']['interval_score80_log_return']-1):.2f}%; the descriptive 95% score-reduction interval is {ci(iv['comparisons']['63']['adaptive_vs_central']['absolute_gain'])}. No finite-year, per-stock or distribution-free coverage guarantee is claimed.

| Year | Method | Coverage | Width | Interval score |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(yeariv)}

## Verification and elapsed time

- All 172 inventory paths and hashes match. All 211 protected inputs/manuscript files remain unchanged.
- Every raw and historical native-calibrated E21 parent score and all published annual endpoints reproduce before interpretation.
- Role masks, unique issue/asset row keys, horizon shapes, chronological calibration maturity, source/gap identities and absence of 2021 outcomes pass.
- Component-label invariance, standardized shape moments, common centers, swapped variances, identical-model swaps and the Gaussian null pass. Annual bridge and spread/shape credits close at floating-point precision.
- Analytic CRPS agrees with independent CDF integration, maximum error {v['numerical']['CRPS_independent_CDF_integration_max_error']:.3g}. Stable NLL agrees with direct mixture-density computation.
- Frequency-weighted bootstrap reduction matches explicit paired seed/date reindexing. Calendar block indices match the archived implementation exactly in the verification checks.
- Future-label, held-out-label and masked-label perturbations cannot alter earlier interval levels. Gamma=0 exactly reproduces static endpoints. Actual annual held-out outcome perturbation also leaves issued levels unchanged.
- All annual held-out interval metrics were independently reaggregated from issued endpoints; maximum error {v['observed_intervals']['max_metric_absolute_error']:.3g}. Sampled issued endpoint CDF residual is at most {v['observed_intervals']['max_issued_quantile_CDF_error']:.3g}. All {v['observed_intervals']['observed_feedback_events_checked']} observed feedback records match their original issued intervals and delayed state update.
- Distribution parameter hashes before and after adaptation are identical, so the underlying forecast CRPS/NLL are unchanged. Interval score is a distinct endpoint-based quantity.

Recorded computation-phase elapsed seconds: reproduction {phase_times['reproduce']:.2f}, matched study {phase_times['matched']:.2f}, annual plus interval study {phase_times['annual']:.2f}. The last two ran concurrently as CPU processes. First execution receipt through last computation receipt spans {wall:.2f} wall-clock seconds, including pauses between commands; implementation, verification and writing time are additional. Encoder optimizer updates: zero. Quantile inversions used vectorized 44-iteration bisection, with an analytic Gaussian shortcut.


'''
    (OUT/'RESULTS.md').write_text(text);REVIEW.mkdir(parents=True,exist_ok=True);(REVIEW/'RESULTS.md').write_text(text)
    h=read(OUT/'horizon_metrics.json')
    with (OUT/'horizon_metrics.csv').open('w',newline='') as f:
        rows=[{'fold':fold,'variant':variant,'horizon':horizon,**metrics}
              for fold,variants in h['folds'].items() for variant,horizons in variants.items() for horizon,metrics in horizons.items()]
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    make_figures(s,a,iv)
    shutil.copy2(protocol_source(),OUT/'SOL_EXPERIMENT_BRIEF.md')
    config=read(OUT/'PROTOCOL.json')
    manifest={'completed_at':utc(),'status':'complete','source_manifest':config,'neural_updates':0,
        'implementation':{str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')},
        'outputs':{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['manifest.json','STATUS.json']},
        'computation_phase_seconds':phase_times,'execution_receipt_span_seconds':wall,'verification_passed':True,
        'reporting_metadata_only_correction':read(OUT/'reporting_metadata_correction.json'),
        'paper_claim':'retrospective location/spread/shape diagnosis; no material JEPA objective advantage established'}
    save(OUT/'manifest.json',manifest)
    save(OUT/'STATUS.json',{'status':'complete','at':utc(),'results':OUT/'RESULTS.md','verification_passed':True})
    print(json.dumps({'results':str(OUT/'RESULTS.md'),'figures':3,'verification_passed':True}))

if __name__=='__main__':main()
