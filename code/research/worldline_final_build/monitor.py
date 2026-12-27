"""Input-only conditional response monitor and delayed evidence records."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import digamma,logsumexp

from .changepoint import ConditionalBOCPD,basis,control_profile,prior_from_history,response_evidence,student_logpdf


def serializable(value):
    if isinstance(value,dict):
        return {k:serializable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [serializable(v) for v in value]
    if isinstance(value,np.ndarray):
        return serializable(value.tolist())
    if isinstance(value,np.generic):
        return serializable(value.item())
    if isinstance(value,float) and not np.isfinite(value):
        return None
    return value


def episodes(times,scores,allowed,threshold):
    raw = (np.asarray(scores)>=threshold)&np.asarray(allowed,bool)
    result,last = [],-10**9
    for i,t in enumerate(times):
        if i<4 or t-last<60:
            continue
        channels = np.flatnonzero((raw[i-4:i+1].sum(0)>=3)&np.asarray(allowed[i],bool))
        if len(channels):
            result.append({"time":int(t),"channels":channels.tolist()})
            last = t
    return result


def posterior(profile):
    """Recover a linear control's exact weighted NIG parameters."""
    a = 2.+.5*profile.observations
    b = np.exp(2*profile.log_scale+digamma(a))
    v = profile.covariance/(b/(a-1))[:,None,None]
    return {"mean":profile.mean[:,None].copy(),"covariance":v[:,None].copy(),
            "alpha":a[:,None].copy(),"beta":b[:,None].copy(),
            "log_weight":np.zeros((len(a),1)),"observations":profile.observations[:,None].copy()}


def mixture_logpdf(state,factors,returns):
    x = basis(factors)
    mean,cov = state["mean"][0],state["covariance"][0]
    a,b = state["alpha"][0],state["beta"][0]
    location = x@mean.T
    leverage = np.einsum("tp,spq,tq->ts",x,cov,x)
    scale2 = b/a*(1+leverage)
    return logsumexp(state["log_weight"][0]+student_logpdf(returns[:,None],location,scale2,2*a),axis=1)


def confirmation(states,factors,returns,observed,seed=171173,draws=2048):
    """Two disjoint windows, joint parameter/calendar uncertainty, conservative intervals.

    One parameter draw per model is reused in BOTH windows. Whole calendar
    blocks retain serial dependence. Simultaneous marginal score bounds use a
    union bound; no independence between overlapping fitted controls is needed.
    These are model-based uncertainty diagnostics, not a calibrated identity test.
    """
    if len(factors)<60:
        return {"status":"awaiting_two_matured_disjoint_30_session_windows","matured_observations":len(factors)}
    x = basis(np.asarray(factors[:60],float))
    y = np.asarray(returns[:60],float)
    admitted = np.asarray(observed[:60],bool)&np.isfinite(y)&np.isfinite(x).all(1)
    if any(admitted[i:i+30].sum()<24 for i in (0,30)):
        return {"status":"insufficient_evidence","reason":"fewer_than_24_valid_outcomes_in_a_confirmation_window"}
    rng = np.random.default_rng(seed)
    scores,point = {},{}
    for name,state in states.items():
        weights = np.exp(state["log_weight"][0])
        weights /= weights.sum()
        component = rng.choice(len(weights),size=draws,p=weights)
        a,b = state["alpha"][0,component],state["beta"][0,component]
        variance = 1/rng.gamma(a,1/b)
        v = state["covariance"][0,component]
        values,vectors = np.linalg.eigh(v)
        square = vectors*np.sqrt(np.maximum(values,0))[:,None,:]
        z = rng.normal(size=(draws,10))
        coefficient = state["mean"][0,component]+np.einsum("dpq,dq->dp",square,z)*np.sqrt(variance[:,None])
        residual = y[None]-coefficient@x.T
        loss = .5*(np.log(2*np.pi*variance)[:,None]+residual**2/variance[:,None])
        scores[name] = np.where(admitted[None],loss,np.nan)
        exact = -mixture_logpdf(state,factors[:60],y)
        point[name] = [float(np.mean(exact[i:i+30][admitted[i:i+30]])) for i in (0,30)]
    # The same calendar-block resamples are used for all fitted models.
    indexes = []
    for first in (0,30):
        starts = rng.integers(0,26,size=(draws,6))
        indexes.append((starts[:,:,None]+np.arange(5)[None,None]).reshape(draws,30)+first)
    intervals = {}
    alpha = .05/(len(states)*2)
    for name,values in scores.items():
        averages = np.column_stack([np.nanmean(np.take_along_axis(values,index,axis=1),axis=1) for index in indexes])
        intervals[name] = np.quantile(averages,[alpha/2,1-alpha/2],axis=0).T.tolist()
    robust = all(intervals["updated"][j][1]<intervals[name][j][0]
                 for name in states if name!="updated" for j in (0,1))
    return {"status":"persistent_response_evidence" if robust else "insufficient_evidence",
            "point_NLL_by_window":point,"simultaneous_score_intervals":intervals,
            "draws":draws,"calendar_block_sessions":5,"model_parameters_shared_across_windows":True,
            "overlapping_model_independence_assumed":False,"interval_union_bound_family":len(states)*2,
            "two_windows_disjoint":True,"windows_are_independent":False,
            "interpretation":"conditional working-posterior and block-resampling evidence; economic cause unresolved"}


class ResponseMonitor:
    def __init__(self,forecaster,query_bank=None,qualification=None):
        self.forecaster = forecaster
        self.source = forecaster.source
        base = forecaster.folder
        bank = query_bank or json.loads((base/"m6_query_bank.json").read_text())
        self.queries = np.asarray(bank["queries"],float)
        self.scales = np.asarray(bank["fit_factor_scales"],float)
        self.qualification = qualification or json.loads((base/"m6_qualification.json").read_text())

    def analyze(self,ticker,as_of=None,*,save_directory=None):
        if save_directory:
            Path(save_directory).mkdir(parents=True,exist_ok=True)
        s = self.source
        as_of = str(as_of or s.sessions[-1])[:10]
        t = s.issue_index(as_of)
        if ticker not in self.forecaster.symbols:
            return {"ticker":ticker,"as_of":as_of,"status":"unsupported","reason":"unknown_symbol"}
        target = self.forecaster.symbols[ticker]
        part = np.flatnonzero(s.segment==s.segment[t])
        part = part[part<=t]
        raw = np.asarray(s.arrays["stock"][part,target,0],float)
        known = np.isfinite(raw)&(raw>-1)
        if not known.any():
            return {"ticker":ticker,"as_of":as_of,"status":"unsupported","reason":"no_observed_segment"}
        start = int(np.flatnonzero(known)[0])
        warm_end = None
        for end in range(start+251,len(part)):
            if known[end-251:end+1].sum()>=227:
                warm_end = end
                break
        if warm_end is None or len(part)-warm_end<92:
            return {"ticker":ticker,"as_of":as_of,"status":"unsupported","reason":"warmup_or_90_session_comparison_unavailable"}
        warm_start = warm_end-251
        # Pick once at the lawful warm-up endpoint, then keep the same panel.
        pool = np.flatnonzero(s.canonical&(s.roles=="fit")&(s.ciks!=s.ciks[target]))
        pool = pool[np.argsort(s.ciks[pool],kind="stable")]
        rng = np.random.default_rng(171170)
        pool = rng.permutation(pool)
        selected = []
        for asset in pool:
            r = np.asarray(s.arrays["stock"][part[warm_start:warm_end+1],asset,0])
            if (np.isfinite(r)&(r>-1)).sum()>=227:
                selected.append(int(asset))
                if len(selected)==7:
                    break
        if len(selected)<7:
            return {"ticker":ticker,"as_of":as_of,"status":"unsupported","reason":"fixed_fit_issuer_reference_panel_unavailable"}
        assets = np.array([target]+selected)
        dates = part[warm_start:]
        capital = np.asarray(s.arrays["stock"][dates[:,None],assets[None],0],float)
        observed = np.isfinite(capital)&(capital>-1)&~np.asarray(s.arrays["unsafe_transition"][dates[:,None],assets[None]],bool)
        with np.errstate(invalid="ignore",divide="ignore"):
            y = np.where(observed,np.log1p(capital),np.nan)
        factors = np.asarray(s.arrays["log_drivers"][dates],float)/self.scales
        prior = prior_from_history(factors[:252],y[:252],observed[:252])
        monitor = ConditionalBOCPD(prior)
        profiles,states = {},{}
        current_records,times,scores,allowed = [],[],[],[]
        candidate_states = {}
        threshold = float(self.qualification["threshold"])
        for i in range(252,len(dates)):
            monitor.update(factors[i],y[i],observed[i])
            full = monitor.profile()
            profiles[i] = full
            states[i] = {key:value.copy() for key,value in monitor.state_dict().items()}
            if i<342:
                continue
            recent = monitor.profile(recent=True)
            evidence = response_evidence(recent,profiles[i-90],self.queries,np.sqrt(prior[3][0]))
            evidence["allowed"] = [flag and bool(observed[i,0]) for flag in evidence["allowed"]]
            times.append(i)
            scores.append(evidence["score"])
            allowed.append(evidence["allowed"])
            events = episodes(times,scores,allowed,threshold)
            if events and events[-1]["time"]==i:
                updated = {k:v.copy() for k,v in monitor.state_dict().items()}
                eligible = (updated["run_length"]<=90)&(updated["observations"]>=16)
                for j in range(len(assets)):
                    if not eligible[j].any():
                        raise RuntimeError("Candidate lacks an admitted recent segment")
                updated["log_weight"] = np.where(eligible,updated["log_weight"],-np.inf)
                updated["log_weight"] -= logsumexp(updated["log_weight"],axis=1)[:,None]
                rolling = control_profile(factors[252:i+1],y[252:i+1],observed[252:i+1],prior,"rolling")
                discounted = control_profile(factors[252:i+1],y[252:i+1],observed[252:i+1],prior,"discounted")
                candidate_states[i] = {"old":states[i-90],"updated":updated,
                                        "rolling":posterior(rolling),"discounted":posterior(discounted)}
                current_records.append({"candidate_session":str(s.sessions[dates[i]]),"index":i,
                     "channels":events[-1]["channels"],"score":evidence["score"],"recent_run_mass":evidence["recent_mass"],
                     "response_rms":evidence["response_rms"],"residual_scale_ratio":evidence["residual_scale_ratio"],
                     "supported_query_fraction":evidence["query_support_fraction"],"shared_response_rms":evidence["shared_response_rms"],
                     "confirmation_windows":[[i+1,i+30],[i+31,i+60]],"attribution":"cause unknown"})
            if i-91 in profiles:
                del profiles[i-91]
                del states[i-91]
        for record in current_records:
            i = record["index"]
            posterior_states = candidate_states[i]
            record["confirmation"] = confirmation(posterior_states,factors[i+1:min(i+61,len(dates))],
                 y[i+1:min(i+61,len(dates)),0],observed[i+1:min(i+61,len(dates)),0],seed=171173+i)
            persistent = record["confirmation"]["status"]=="persistent_response_evidence"
            record["status"] = "persistent_response_change" if persistent else "response_change_candidate"
            record["exploratory"] = not self.qualification["monitor_qualification"]
            if save_directory:
                destination = Path(save_directory)
                destination.mkdir(parents=True,exist_ok=True)
                for name,state in posterior_states.items():
                    np.savez_compressed(destination/f"{ticker}_{record['candidate_session']}_{name}.npz",**state)
        latest = current_records[-1] if current_records else None
        active = bool(latest and len(dates)-1-latest["index"]<=90)
        current_observed = bool(observed[-1,0] and np.isfinite(factors[-1]).all())
        status = (latest["status"] if active else "insufficient_evidence") if current_observed else "unsupported"
        report = {"ticker":ticker,"cik":str(s.ciks[target]),"as_of":as_of,"status":status,
             "monitor_qualification":bool(self.qualification["monitor_qualification"]),
             "interpretation":"exploratory response diagnostics" if not self.qualification["monitor_qualification"] else "qualified observable-response monitor; economic cause unresolved",
             "source_version":self.forecaster.meta["source_version"],"monitor_version":"worldline_final_m6_v2",
             "clock":"current conditional observation scored before update; no neural weight changes",
             "fixed_reference_tickers":[str(s.names[j]) for j in selected],"fixed_reference_ciks":[str(s.ciks[j]) for j in selected],
             "reference_initialized_at":str(s.sessions[dates[251]]),"reference_pool":"canonical fit issuers only, target CIK excluded",
             "threshold":threshold,"candidates":current_records,"latest_evidence":evidence,
             "active_candidate_within_90_sessions":active,
             "current_observation_admitted":current_observed,
             "latest_historical_candidate_status":latest["status"] if latest else None,
             "business_evidence_status":"requires independently dated review; no acquisition-to-label rule",
             "confirmed_identity_migration":False,"forecast_surprise":"requires an immutable prior-issued receipt",
             "maximum_discarded_mass":float(monitor.max_discarded_mass.max()),
             "scope":"modern-vintage current-constituent-conditioned history; missing/weak directions remain unknown"}
        if save_directory:
            np.savez_compressed(Path(save_directory)/f"{ticker}_{as_of}_monitor_state.npz",**monitor.state_dict())
        return serializable(report)
