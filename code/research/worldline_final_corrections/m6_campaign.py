"""One frozen M6 v3 corrected-global-statistic replication, complete-panel calibration and fixed endpoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import itertools
import math
from pathlib import Path
import time

import numpy as np

from .common import BUILD, M6, V2, PROJECT, SOURCE, read, save, sha, utc
from .changepoint import ConditionalBOCPD,Profile,basis,control_profile,prior_from_history,response_evidence,student_logpdf

NULLS = ("stable","market_volatility","common_slope","weak_excitation","missingness",
         "observed_correlation","omitted_correlation","nonlinear_environment")
CHANGES = ("issuer_slope","sector_slope","issuer_residual_scale")
IDENTIFIABLE_NULLS = ("stable","market_volatility","common_slope","observed_correlation","nonlinear_environment")
GRID = [.50,.75,.90,.95,.99,.995]
METHODS = ("BOCPD","ROLLING_LINEAR","DISCOUNTED_LINEAR")
UNITS = np.array([.01,.006,.005])


def fixtures():
    rng = np.random.default_rng(171171)
    f = rng.normal(size=(220,3))
    y = f@np.array([.01,-.002,.003])+rng.normal(0,.01,len(f))
    prior = prior_from_history(f[:32],y[:32,None],np.ones((32,1),bool))
    monitor = ConditionalBOCPD(prior,exact=True)
    x = basis(f[32:])
    prior_m,prior_v,prior_a,prior_b = prior
    precision = np.linalg.inv(prior_v[0])
    for index in range(48):
        monitor.update(f[32+index],np.array([y[32+index]]))
        row = np.flatnonzero(monitor.run_length[0]==index+1)[0]
        design,outcome = x[:index+1],y[32:33+index]
        post_precision = precision+design.T@design
        covariance = np.linalg.solve(post_precision,np.eye(10))
        mean = covariance@(precision@prior_m[0]+design.T@outcome)
        beta = prior_b[0]+.5*(outcome@outcome+prior_m[0]@precision@prior_m[0]-mean@post_precision@mean)
        np.testing.assert_allclose(monitor.mean[0,row],mean,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(monitor.covariance[0,row],covariance,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(monitor.beta[0,row],beta,rtol=1e-10,atol=1e-12)
    # A reset's likelihood changes with the observation, unlike the broken H-only formula.
    left,right = ConditionalBOCPD(prior),ConditionalBOCPD(prior)
    for i in range(32,48):
        left.update(f[i],[y[i]])
        right.update(f[i],[y[i]])
    left.update(f[48],[y[48]])
    right.update(f[48],[.2])
    reset_left = np.exp(left.log_weight[0,left.run_length[0]==1]).item()
    reset_right = np.exp(right.log_weight[0,right.run_length[0]==1]).item()
    assert abs(reset_left-reset_right)>1e-8
    old_mean = left.mean.copy()
    old_r = left.run_length.copy()
    left.update(f[49],[np.nan],observed=[False])
    for j,r in enumerate(old_r[0]):
        k = np.flatnonzero(left.run_length[0]==r+1)
        if len(k):
            np.testing.assert_array_equal(left.mean[0,k[0]],old_mean[0,j])
    exact,pruned = ConditionalBOCPD(prior,exact=True),ConditionalBOCPD(prior)
    density_error,mass_error = [],[]
    for i in range(32,220):
        a,b = exact.update(f[i],[y[i]]),pruned.update(f[i],[y[i]])
        density_error.append(abs(a["log_density"][0]-b["log_density"][0]))
        ea,pa = np.exp(exact.log_weight[0]),np.exp(pruned.log_weight[0])
        mass_error.append(abs(ea[exact.run_length[0]<=90].sum()-pa[pruned.run_length[0]<=90].sum()))
    assert max(density_error)<.02 and max(mass_error)<.02
    covariance = np.array([[1.,.8,0],[.8,1.,0],[0,0,1.]])
    beta = np.array([1.,1.,0.])
    full = beta@covariance@beta
    diagonal = (beta**2*np.diag(covariance)).sum()
    assert abs(full-diagonal-1.6)<1e-12
    result = {"at":utc(),"closed_form_NIG_rank_update":True,"score_before_update":True,
              "observation_dependent_reset_mass":True,"missing_values_not_zero_imputed":True,
              "float64_Cholesky":True,"pruning_max_log_density_error":max(density_error),
              "pruning_max_recent_mass_error":max(mass_error),"full_factor_covariance_counterexample":full-diagonal}
    save(M6 / "NUMERICAL_FIXTURES.json",result)
    return result


def freeze():
    M6.mkdir(parents=True,exist_ok=True)
    if (M6 / "PROTOCOL_FREEZE.json").exists():
        frozen = read(M6 / "PROTOCOL_FREEZE.json")
        for relative,digest in frozen["code"].items():
            assert sha(PROJECT/relative)==digest,"M6 implementation changed after freeze"
        return
    fixtures()
    from .constructs import run as construct_checks
    construct_checks()
    dates = np.asarray(read(SOURCE / "manifest.json")["sessions"])
    factors = np.load(SOURCE / "log_drivers.npy",mmap_mode="r")
    rows = np.flatnonzero((dates<="2018-12-31")&np.isfinite(factors).all(1))
    scale = np.sqrt(np.mean(np.asarray(factors[rows],float)**2,axis=0))
    rng = np.random.default_rng(171170)
    observed = np.asarray(factors[rng.choice(rows,32,replace=False)],float)/scale
    corners = np.array(list(itertools.product((-1.,0.,1.),repeat=3)))
    queries = np.r_[observed,corners]
    save(M6 / "query_bank.json",{"queries":queries,"observed_count":32,"diagnostic_count":27,
         "fit_factor_scales":scale,"fit_end":"2018-12-31","seed":171170,
         "diagnostic_corners_are_not_observed_support":True})
    np.testing.assert_array_equal(queries,np.asarray(read(V2/"query_bank.json")["queries"]))
    code_files = [Path(__file__),Path(__file__).with_name("changepoint.py"),Path(__file__).with_name("constructs.py"),
                  PROJECT/"code/research/worldline_final/change.py",PROJECT/"code/research/worldline_final_build/changepoint.py"]
    save(M6 / "PROTOCOL_FREEZE.json",{"at":utc(),"schema":"worldline_final_m6_v3",
         "code":{str(p.relative_to(PROJECT)):sha(p) for p in code_files},
         "query_bank_sha256":sha(M6/"query_bank.json"),"numerical_fixtures_sha256":sha(M6/"NUMERICAL_FIXTURES.json"),
         "worlds":NULLS+CHANGES,"null_calibration_repetitions":64,"test_repetitions":128,
         "calibration_seed":"37117000+10000*null_world_index+repetition",
         "test_seed":"47117000+10000*all_world_index+repetition",
         "monitor_dates":[593,844],"onset_unknown":[610,650],"warmup_observations":252,
         "hazard":1/252,"retain":64,"maximum":256,"discard_mass_limit":.001,
         "prior":"warm-up quadratic ridge center; precision 1 intercept/linear, 4 quadratic; IG(2,past residual variance)",
         "clock":"score state t-1 before consuming y_t; reset before observation; r>=1",
         "score":"largest eta with simultaneous finite-query RMS lower bound > .1*past residual scale and P(r<=90)>=eta; risk unchanged from v2",
         "effect_tail_interpretation":"Bonferroni Student-t working simultaneous query bounds; empirical validity requires full-panel qualification",
         "old_statistic_and_risk_preserved":True,"query_weights":"1/59 including unsupported queries as zero lower-bound contribution",
         "reference":"all 7 other simulated companies; fixed panel; mean; Cauchy bound on unknown peer estimation covariance",
         "mean_support":"at least 16 observations; at least half of fixed queries have delta SE<=2*past residual scale; numerical approximation valid",
         "risk_support":"at least 16 observations, log-scale ratio SE<=1, numerical approximation valid",
         "minimum_mean_effect":.1,"minimum_scale_ratio":1.25,
         "controls":"63-session rolling and half-life-63 discounted linear NIG regressions; same inputs and query/effect readout",
         "threshold_grid":GRID,"threshold_rule":"lowest with joint 3-of-5 / 60-session episode Wilson upper<=.10 in each identifiable company-specific null",
         "calibration_gate_worlds":IDENTIFIABLE_NULLS,"episode_persistence":[3,5],"refractory_sessions":60,
         "failed_calibration_reporting_threshold":.995,"failure_never_promoted":True,
         "test_tuning":False,"neural_updates":0,"old_results_preserved":True,
         "scope":"fresh draws of inspected simulator families; no new real regime or identity labels"})


def emitted(times,scores,allowed,threshold):
    """One joint episode clock: neither channel can bypass the refractory rule."""
    raw = (np.asarray(scores)>=threshold)&np.asarray(allowed,bool)
    events = []
    last = -10**9
    for i,t in enumerate(times):
        if i<4 or t-last<60:
            continue
        channels = np.flatnonzero((raw[i-4:i+1].sum(0)>=3)&np.asarray(allowed[i],bool))
        if len(channels):
            events.append({"time":int(t),"channels":channels.tolist()})
            last = t
    return events


def measure(seed,world,queries):
    # Frozen simulator is read-only; no neural profile or old detector is called.
    from worldline_final.change import simulate
    simulation = simulate(seed,world)
    f = simulation["factors"]/UNITS
    y,observed = simulation["returns"],simulation["observed"]
    prior = prior_from_history(f[:252],y[:252],observed[:252])
    monitor = ConditionalBOCPD(prior)
    history = {method:{} for method in METHODS}
    result = {method:{"score":[],"old_score":[],"allowed":[],"response_rms":[],"scale_ratio":[],"query_support":[],"shared_rms":[],"recent_mass":[]} for method in METHODS}
    maximum_discarded = 0.
    for t in range(252,845):
        monitor.update(f[t],y[t],observed[t])
        maximum_discarded = max(maximum_discarded,float(monitor.discarded_mass.max()))
        if t<503:
            continue
        profiles = {"BOCPD":monitor.profile(recent=False)}
        for method,kind in (("ROLLING_LINEAR","rolling"),("DISCOUNTED_LINEAR","discounted")):
            profiles[method] = control_profile(f[252:t+1],y[252:t+1],observed[252:t+1],prior,kind)
        for method,profile in profiles.items():
            history[method][t] = profile
            if t<593:
                continue
            current = monitor.profile(recent=True) if method=="BOCPD" else profile
            previous = history[method][t-90]
            evidence = response_evidence(current,previous,queries,np.sqrt(prior[3][0]))
            evidence["allowed"] = [flag and bool(observed[t,0]) for flag in evidence["allowed"]]
            destination = result[method]
            for key,source in (("score","score"),("old_score","old_score"),("allowed","allowed"),("response_rms","response_rms"),
                               ("scale_ratio","residual_scale_ratio"),("query_support","query_support_fraction"),
                               ("shared_rms","shared_response_rms"),("recent_mass","recent_mass")):
                destination[key].append(evidence[source])
            if t-91 in history[method]:
                del history[method][t-91]
    for method in METHODS:
        result[method] = {k:np.asarray(v) for k,v in result[method].items()}
    return result,simulation["onset"],maximum_discarded


def case(task):
    phase,world_index,world,repetition = task
    folder = M6 / phase
    path = folder / f"{world}_{repetition:03d}.json"
    if path.exists():
        return str(path)
    seed = (37117000 if phase=="calibration" else 47117000)+10000*world_index+repetition
    queries = np.asarray(read(M6/"query_bank.json")["queries"])
    start = time.monotonic()
    result,onset,discarded = measure(seed,world,queries)
    folder.mkdir(parents=True,exist_ok=True)
    arrays = {}
    times = np.arange(593,845)
    records = {}
    for method,values in result.items():
        records[method] = {"grid":{},"mean_support_fraction":float(values["allowed"][:,0].mean()),
             "risk_support_fraction":float(values["allowed"][:,1].mean()),
             "query_support_fraction":float(values["query_support"].mean()),
             "shared_response_rms_max":float(np.nanmax(values["shared_rms"]))}
        for threshold in GRID:
            events = emitted(times,values["score"],values["allowed"],threshold)
            channel = 1 if world=="issuer_residual_scale" else 0
            correct = [e["time"] for e in events if channel in e["channels"] and onset<=e["time"]<=onset+90]
            records[method]["grid"][str(threshold)] = {"any_alert":bool(events),"events":events,
                 "detected_within_90":bool(correct),"delay":correct[0]-onset if correct else None,
                 "proper_channel":channel,"unconditional_denominator":1}
        v2_threshold=read(V2/"CALIBRATION_SELECTION.json")["thresholds"][method]
        old_events=emitted(times,values["old_score"],values["allowed"],v2_threshold)
        channel=1 if world=="issuer_residual_scale" else 0
        correct=[e["time"] for e in old_events if channel in e["channels"] and onset<=e["time"]<=onset+90]
        records[method]["old_score_at_v2_threshold"]={"threshold":v2_threshold,"events":old_events,
            "any_alert":bool(old_events),"detected_within_90":bool(correct),"delay":correct[0]-onset if correct else None}
        arrays.update({method+"__"+key:value for key,value in values.items()})
    np.savez_compressed(path.with_suffix(".npz"),times=times,**arrays)
    save(path,{"world":world,"seed":seed,"onset":onset,"onset_given_to_monitor":False,
         "methods":records,"maximum_discarded_mass":discarded,"seconds":time.monotonic()-start,
         "observable_change_cause":"unknown" if world=="omitted_correlation" else "simulated only",
         "old_false_attribution_metric_retained":world in NULLS})
    return str(path)


def summarize(phase,thresholds):
    from worldline_models.company_response_v3_1.detector import wilson
    result = {method:{} for method in METHODS}
    for world in (NULLS if phase=="calibration" else NULLS+CHANGES):
        records = [read(p) for p in sorted((M6/phase).glob(world+"_*.json"))]
        for method in METHODS:
            threshold = thresholds[method]
            rows = [r["methods"][method] for r in records]
            grid = [r["grid"][str(threshold)] for r in rows]
            alerts = sum(r["any_alert"] for r in grid)
            count = sum(r["detected_within_90"] for r in grid)
            delays = [r["delay"] for r in grid if r["delay"] is not None]
            n = len(rows)
            result[method][world] = {"trials":n,"any_alert_count":alerts,"any_alert_rate":alerts/n,
                 "annual_any_alert_CI95":wilson(alerts,n),"correct_channel_detection_count":count,
                 "detected_within_90_rate":count/n,"detection_CI95":wilson(count,n),
                 "median_delay":float(np.median(delays)) if delays else None,
                 "delay_quantiles":np.quantile(delays,[.1,.5,.9]).tolist() if delays else [],
                 "mean_support_fraction":float(np.mean([r["mean_support_fraction"] for r in rows])),
                 "risk_support_fraction":float(np.mean([r["risk_support_fraction"] for r in rows])),
                 "query_support_fraction":float(np.mean([r["query_support_fraction"] for r in rows])),
                 "old_false_attribution_count":alerts if world in NULLS else None,
                 "cause_identified":False,"unconditional_denominator":n,
                 "old_score_at_frozen_v2_threshold":{
                     "any_alert_count":sum(r["old_score_at_v2_threshold"]["any_alert"] for r in rows),
                     "detected_within_90_count":sum(r["old_score_at_v2_threshold"]["detected_within_90"] for r in rows)}}
    return result


def run(workers=2):
    freeze()
    for phase,worlds,repetitions in (("calibration",NULLS,64),("test",NULLS+CHANGES,128)):
        if phase=="test" and not (M6/"CALIBRATION_SELECTION.json").exists():
            raise RuntimeError("Test phase requires frozen calibration selection")
        tasks = [(phase,i,w,r) for i,w in enumerate(worlds) for r in range(repetitions)]
        pending = [task for task in tasks if not (M6/phase/f"{task[2]}_{task[3]:03d}.json").exists()]
        complete = len(tasks)-len(pending)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(case,task) for task in pending]
            for future in as_completed(futures):
                future.result()
                complete += 1
                if complete%8==0 or complete==len(tasks):
                    save(M6/"status.json",{"phase":phase,"done":complete,"total":len(tasks),"at":utc(),"workers":workers})
        if phase=="calibration":
            grid_results = {}
            thresholds,qualified = {},{}
            for threshold in GRID:
                grid_results[str(threshold)] = summarize("calibration",{m:threshold for m in METHODS})
            for method in METHODS:
                candidates = [threshold for threshold in GRID if all(
                    grid_results[str(threshold)][method][w]["annual_any_alert_CI95"][1]<=.10 for w in IDENTIFIABLE_NULLS)]
                thresholds[method] = candidates[0] if candidates else .995
                qualified[method] = bool(candidates)
            save(M6/"CALIBRATION_SELECTION.json",{"at":utc(),"thresholds":thresholds,"calibration_pass":qualified,
                 "all_grid_results":grid_results,"test_results_used":False,
                 "unqualified_threshold_fallback_is_reporting_only":True})
    selection = read(M6/"CALIBRATION_SELECTION.json")
    results = summarize("test",selection["thresholds"])
    qualification = {}
    ordinary = ("stable","market_volatility","common_slope","observed_correlation","omitted_correlation","nonlinear_environment","issuer_slope","sector_slope","issuer_residual_scale")
    for method,worlds in results.items():
        false_ok = all(worlds[w]["annual_any_alert_CI95"][1]<=.10 for w in IDENTIFIABLE_NULLS)
        power = all(worlds[w]["detected_within_90_rate"]>=.70 for w in CHANGES)
        support = all(worlds[w][channel]>=.80 for w in ordinary for channel in ("mean_support_fraction","risk_support_fraction"))
        qualification[method] = {"calibration":selection["calibration_pass"][method],"false_alert_gate":false_ok,
            "power_gate":power,"ordinary_support_gate":support,
            "monitor_qualification":bool(selection["calibration_pass"][method] and false_ok and power and support)}
    save(M6/"RESULTS.json",{"at":utc(),"thresholds":selection["thresholds"],"results":results,"qualification":qualification,
         "test_tuning":False,"old_world_effects_and_dates_retained":True,"fresh_simulator_draws":True,
         "economic_identity_validation":False,"neural_weights_updated":False,
         "stop_decision":"fixed suite complete; failed methods remain exploratory; no new detector search"})
    save(M6/"status.json",{"phase":"complete","done":1920,"total":1920,"at":utc()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-only",action="store_true")
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    if args.freeze_only:
        freeze()
    else:
        run(args.workers)


if __name__ == "__main__":
    main()
