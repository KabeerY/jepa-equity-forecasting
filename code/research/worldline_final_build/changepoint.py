"""Conditional Normal-Inverse-Gamma BOCPD, reset before the current observation.

This module uses only observed driver/return data. Posterior assumptions are
working models; frequentist alert qualification is a separate saved result.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import gammaln, logsumexp, digamma, polygamma, stdtr


def basis(factors):
    f = np.asarray(factors,dtype=np.float64)
    a,b,c = np.moveaxis(f,-1,0)
    return np.stack((np.ones_like(a),a,b,c,a*a,b*b,c*c,a*b,a*c,b*c),axis=-1)


def student_logpdf(y, location, scale2, df):
    z2 = (y-location)**2/scale2
    return (gammaln((df+1)/2)-gammaln(df/2)-.5*np.log(df*np.pi*scale2)
            -(df+1)/2*np.log1p(z2/df))


def prior_from_history(factors,returns,observed):
    x = basis(factors)
    y = np.asarray(returns,float)
    n,p = y.shape[1],x.shape[-1]
    center,variance = np.zeros((n,p)),np.ones(n)*1e-4
    precision = np.diag([1.,1.,1.,1.,4.,4.,4.,4.,4.,4.])
    for j in range(n):
        valid = np.asarray(observed[:,j],bool)&np.isfinite(y[:,j])&np.isfinite(x).all(1)
        if valid.sum() < 32:
            raise ValueError("Insufficient lawful issuer warm-up; population fallback not fitted")
        a,b = x[valid],y[valid,j]
        cholesky = np.linalg.cholesky(a.T@a+precision)
        center[j] = np.linalg.solve(cholesky.T,np.linalg.solve(cholesky,a.T@b))
        variance[j] = max(float(np.mean((b-a@center[j])**2)),1e-8)
    return center,np.broadcast_to(np.linalg.inv(precision),(n,p,p)).copy(),np.full(n,2.),variance


@dataclass
class Profile:
    mean: np.ndarray
    covariance: np.ndarray
    log_scale: np.ndarray
    log_scale_variance: np.ndarray
    recent_mass: np.ndarray
    observations: np.ndarray
    approximation_ok: np.ndarray


class ConditionalBOCPD:
    def __init__(self,prior,*,hazard=1/252,retain=64,maximum=256,discard_limit=1e-3,exact=False):
        self.prior = tuple(np.asarray(x,np.float64).copy() for x in prior)
        m,v,a,b = self.prior
        self.mean,self.covariance = m[:,None].copy(),v[:,None].copy()
        self.alpha,self.beta = a[:,None].copy(),b[:,None].copy()
        self.run_length = np.zeros((len(m),1),np.int32)
        self.observations = np.zeros((len(m),1),np.int32)
        self.log_weight = np.zeros((len(m),1))
        self.hazard,self.retain,self.maximum,self.discard_limit = hazard,retain,maximum,discard_limit
        self.exact = exact
        self.steps = 0
        self.discarded_mass = np.zeros(len(m))
        self.max_discarded_mass = np.zeros(len(m))
        self.approximation_ok = np.ones(len(m),bool)
        self.last_predictive = None

    def update(self,factor,returns,observed=None):
        phi = basis(factor)
        y = np.asarray(returns,float)
        valid = np.isfinite(y)&np.isfinite(phi).all()
        if observed is not None:
            valid &= np.asarray(observed,bool)
        safe_phi = np.where(np.isfinite(phi),phi,0.)
        m,v,a,b = self.mean,self.covariance,self.alpha,self.beta
        location = m@safe_phi
        leverage = np.einsum("i,nsij,j->ns",safe_phi,v,safe_phi)
        predictive_scale2 = b/a*(1+leverage)
        old_logpdf = student_logpdf(np.where(valid,y,0.)[:,None],location,predictive_scale2,2*a)
        pm,pv,pa,pb = self.prior
        prior_location = pm@safe_phi
        prior_scale2 = pb/pa*(1+np.einsum("i,nij,j->n",safe_phi,pv,safe_phi))
        reset_pdf = student_logpdf(np.where(valid,y,0.),prior_location,prior_scale2,2*pa)
        old_logpdf = np.where(valid[:,None],old_logpdf,0.)
        reset_pdf = np.where(valid,reset_pdf,0.)
        # Both branch probabilities use the prediction BEFORE consuming y_t.
        log_mass = np.column_stack((math.log(self.hazard)+reset_pdf,
                                   math.log1p(-self.hazard)+self.log_weight+old_logpdf))
        normalization = logsumexp(log_mass,axis=1)
        self.last_predictive = {"log_density":np.where(valid,normalization,np.nan),
             "state_through_previous_observation":True,"admitted":valid.copy()}
        log_mass -= normalization[:,None]
        nm = np.concatenate((pm[:,None],m),axis=1)
        nv = np.concatenate((pv[:,None],v),axis=1)
        na,nb = np.column_stack((pa,a)),np.column_stack((pb,b))
        nr = np.column_stack((np.ones(len(y),np.int32),self.run_length+1))
        nn = np.column_stack((np.zeros(len(y),np.int32),self.observations))
        keep = log_mass.shape[1] if self.exact else min(self.retain,log_mass.shape[1])
        order = np.argsort(-log_mass,axis=1,kind="stable")

        def selected(count):
            indexes = order[:,:count].copy()
            best_growth = np.argmax(log_mass[:,1:],axis=1)+1
            for j in range(len(y)):
                required = (0,int(best_growth[j]))
                for item in required:
                    if item not in indexes[j]:
                        removable = [k for k in range(count-1,-1,-1) if indexes[j,k] not in required]
                        indexes[j,removable[0]] = item
            mass = np.exp(np.take_along_axis(log_mass,indexes,axis=1)).sum(1)
            return indexes,np.maximum(1-mass,0.)

        indexes,discarded = selected(keep)
        if not self.exact and (discarded>self.discard_limit).any() and keep<min(self.maximum,log_mass.shape[1]):
            keep = min(self.maximum,log_mass.shape[1])
            indexes,discarded = selected(keep)
        batch = np.arange(len(y))[:,None]
        nm,nv,na,nb,nr,nn = [value[batch,indexes] for value in (nm,nv,na,nb,nr,nn)]
        log_mass = log_mass[batch,indexes]
        log_mass -= logsumexp(log_mass,axis=1)[:,None]
        # Sherman-Morrison is the exact conjugate rank-one covariance update.
        vec = nv@safe_phi
        denominator = 1+np.einsum("i,nsi->ns",safe_phi,vec)
        error = np.where(valid,y,0.)[:,None]-nm@safe_phi
        nm += np.where(valid[:,None,None],vec*error[...,None]/denominator[...,None],0.)
        nv -= np.where(valid[:,None,None,None],vec[...,None]*vec[...,None,:]/denominator[...,None,None],0.)
        nv = (nv+np.swapaxes(nv,-1,-2))/2
        nb += np.where(valid[:,None],.5*error**2/denominator,0.)
        na += .5*valid[:,None]
        nn += valid[:,None]
        if not (np.isfinite(nm).all() and np.isfinite(nv).all() and np.isfinite(nb).all() and (nb>0).all()):
            raise FloatingPointError("Invalid conjugate regression state")
        self.steps += 1
        if self.steps%32==0:
            np.linalg.cholesky(nv)
        self.mean,self.covariance,self.alpha,self.beta = nm,nv,na,nb
        self.run_length,self.observations,self.log_weight = nr,nn,log_mass
        self.discarded_mass = discarded
        self.max_discarded_mass = np.maximum(self.max_discarded_mass,discarded)
        self.approximation_ok = discarded<=self.discard_limit
        return self.last_predictive

    def profile(self,recent=False):
        weight = np.exp(self.log_weight)
        recent_mass = (weight*(self.run_length<=90)).sum(1)
        eligible = self.observations>=16
        if recent:
            eligible &= self.run_length<=90
        amount = (weight*eligible).sum(1)
        conditional = weight*eligible/np.maximum(amount[:,None],1e-300)
        mean = np.einsum("ns,nsp->np",conditional,self.mean)
        difference = self.mean-mean[:,None]
        coefficient_covariance = self.beta[...,None,None]/(self.alpha[...,None,None]-1)*self.covariance
        covariance = np.einsum("ns,nspq->npq",conditional,
                               coefficient_covariance+difference[...,None]*difference[...,None,:])
        log_scale = .5*(np.log(self.beta)-digamma(self.alpha))
        average_log_scale = (conditional*log_scale).sum(1)
        log_scale_variance = (conditional*(.25*polygamma(1,self.alpha)+(log_scale-average_log_scale[:,None])**2)).sum(1)
        observations = (conditional*self.observations).sum(1)
        ok = self.approximation_ok&(amount>1e-12)&(observations>=16)
        return Profile(mean,covariance,average_log_scale,log_scale_variance,recent_mass,observations,ok)

    def state_dict(self):
        return {key:getattr(self,key) for key in ("mean","covariance","alpha","beta","run_length","observations",
                                                 "log_weight","discarded_mass","max_discarded_mass","approximation_ok")}


def control_profile(factors,returns,observed,prior,kind):
    """Same observed information, linear-only rolling/discounted controls."""
    x = basis(factors)[:,:4]
    y = np.asarray(returns,float)
    if kind=="rolling":
        keep = min(len(x),63)
        x,y,observed = x[-keep:],y[-keep:],observed[-keep:]
        weights = np.ones(len(x))
    elif kind=="discounted":
        weights = 2.**(-np.arange(len(x)-1,-1,-1)/63)
    else:
        raise ValueError(kind)
    n,p = y.shape[1],10
    means,covariance = np.zeros((n,p)),np.zeros((n,p,p))
    log_scale,log_variance,count = np.zeros(n),np.zeros(n),np.zeros(n)
    for j in range(n):
        valid = observed[:,j]&np.isfinite(y[:,j])&np.isfinite(x).all(1)
        a,b,w = x[valid],y[valid,j],weights[valid]
        precision = np.eye(4)+(a.T*w)@a
        cholesky = np.linalg.cholesky(precision)
        inverse = np.linalg.solve(cholesky.T,np.linalg.solve(cholesky,np.eye(4)))
        rhs = prior[0][j,:4]+a.T@(w*b)
        m = inverse@rhs
        alpha = 2.+.5*w.sum()
        beta = max(float(prior[3][j]+.5*((w*b)@b+prior[0][j,:4]@prior[0][j,:4]-m@precision@m)),1e-10)
        means[j,:4] = m
        covariance[j,:4,:4] = beta/(alpha-1)*inverse
        log_scale[j],log_variance[j] = .5*(np.log(beta)-digamma(alpha)),.25*polygamma(1,alpha)
        count[j] = w.sum()
    return Profile(means,covariance,log_scale,log_variance,np.ones(n),count,count>=16)


def response_evidence(current,old,queries,reference_scale):
    """Specific response after a fixed peer mean; conservative unknown peer covariance.

    Effect scores use marginal Student-t working intervals, not an assertion of
    calibrated simultaneous function coverage. Complete-panel simulation tests
    the actual emitted rule and retains shared driver/noise dependence.
    """
    q = basis(queries)
    difference = current.mean-old.mean
    query_mean = difference@q.T
    variance = np.einsum("qp,npk,qk->nq",q,current.covariance+old.covariance,q)
    uncertainty = np.sqrt(np.maximum(variance,0.))
    peer_mean = query_mean[1:].mean(0)
    # Cauchy bound permits arbitrary dependence among reference estimators.
    peer_se = uncertainty[1:].mean(0)
    specific = query_mean[0]-peer_mean
    se = uncertainty[0]+peer_se
    scale = max(float(reference_scale),1e-6)
    supported = (se <= 2*scale)&np.isfinite(se)&np.isfinite(specific)
    supported_fraction = float(supported.mean())
    threshold = .1*scale
    # Conservative lower one-sided tail evidence, averaged on supported queries.
    df = max(min(float(current.observations.min()),float(old.observations.min()))-1,2)
    positive = 1-stdtr(df,(threshold-specific)/np.maximum(se,1e-12))
    negative = stdtr(df,(-threshold-specific)/np.maximum(se,1e-12))
    effect_probability = float(np.mean(np.where(supported,np.maximum(positive,negative),0.)))
    rms = float(np.sqrt(np.mean(specific[supported]**2))) if supported.any() else np.nan
    scale_delta = current.log_scale-old.log_scale
    risk_delta = float(scale_delta[0]-scale_delta[1:].mean())
    risk_se = float(np.sqrt(current.log_scale_variance[0]+old.log_scale_variance[0])+
                    np.sqrt(current.log_scale_variance[1:]+old.log_scale_variance[1:]).mean())
    minimum = math.log(1.25)
    risk_probability = float(max(1-stdtr(df,(minimum-risk_delta)/max(risk_se,1e-12)),
                                 stdtr(df,(-minimum-risk_delta)/max(risk_se,1e-12))))
    allowed = bool(current.approximation_ok.all() and old.approximation_ok.all())
    mean_allowed = allowed and supported_fraction>=.5 and np.isfinite(rms)
    risk_allowed = allowed and np.isfinite(risk_se) and risk_se<=1.
    recent = float(current.recent_mass[0])
    return {"score":[recent*effect_probability if rms>=threshold else 0.,
                     recent*risk_probability if abs(risk_delta)>=minimum else 0.],
            "allowed":[mean_allowed,risk_allowed],"recent_mass":recent,
            "response_rms":rms,"response_standard_error_rms":float(np.sqrt(np.mean(se**2))),
            "query_support_fraction":supported_fraction,"query_supported":supported,
            "response_curve_specific":specific,"response_curve_standard_error":se,
            "residual_scale_ratio":float(np.exp(risk_delta)),"log_scale_ratio_se":risk_se,
            "shared_response_rms":float(np.sqrt(np.mean(peer_mean**2))),
            "cause":"unresolved; observed information set only"}
