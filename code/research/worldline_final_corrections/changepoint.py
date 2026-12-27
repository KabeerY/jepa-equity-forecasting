"""Correct global finite-query response evidence; all estimators stay frozen."""
from __future__ import annotations
import numpy as np
from scipy.special import stdtrit
from worldline_final_build.changepoint import (
    ConditionalBOCPD,Profile,basis,control_profile,prior_from_history,student_logpdf,
    response_evidence as old_response_evidence,
)

GRID = np.array([.5,.75,.9,.95,.99,.995],np.float64)


def global_lower_bounds(delta,standard_error,supported,df,recent_mass,scale):
    """Unsupported queries contribute zero; the original Q remains the divisor."""
    delta,se,supported=np.asarray(delta,float),np.asarray(standard_error,float),np.asarray(supported,bool)
    if delta.ndim!=1 or delta.shape!=se.shape or delta.shape!=supported.shape:
        raise ValueError("Query arrays must share their fixed one-dimensional bank")
    q=len(delta)
    critical=stdtrit(float(df),1-(1-GRID)/(2*q))
    magnitude=np.where(supported[None],np.maximum(np.abs(delta)[None]-critical[:,None]*se[None],0.),0.)
    lower=np.sqrt(np.mean(magnitude**2,axis=1))
    passing=(lower>.1*max(float(scale),1e-6))&(float(recent_mass)>=GRID)
    score=float(GRID[passing].max()) if passing.any() else 0.
    return score,lower,passing


def response_evidence(current,old,queries,reference_scale):
    evidence=old_response_evidence(current,old,queries,reference_scale)
    df=max(min(float(current.observations.min()),float(old.observations.min()))-1,2)
    score,lower,passing=global_lower_bounds(evidence["response_curve_specific"],
        evidence["response_curve_standard_error"],evidence["query_supported"],df,evidence["recent_mass"],reference_scale)
    evidence["old_score"]=list(evidence["score"])
    evidence["score"]=[score,evidence["old_score"][1]]
    evidence["global_RMS_lower_bounds"]=lower
    evidence["passing_confidence_levels"]=passing
    evidence["global_point_RMS_on_supported_queries_with_fixed_denominator"]=float(np.sqrt(np.mean(
        np.where(evidence["query_supported"],evidence["response_curve_specific"],0.)**2)))
    evidence["query_weights"]=1/len(queries)
    evidence["score_definition"]="largest eta with simultaneous global RMS lower bound > tau and recent mass >= eta; original risk channel"
    return evidence
