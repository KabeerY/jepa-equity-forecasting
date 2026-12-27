"""Three convex mean-shrinkage fits followed by the existing scale calibration."""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import brentq,minimize_scalar
from scipy.special import ndtr,logsumexp


def recenter(jepa,pca,alpha):
    w,mu,sd=[np.asarray(v,float) for v in jepa]
    pmean=(np.asarray(pca[0])*np.asarray(pca[1])).sum(-1)
    jmean=(w*mu).sum(-1)
    center=pmean+np.asarray(alpha)[None]*(jmean-pmean)
    return w,mu-jmean[...,None]+center[...,None],sd


def normal_absolute(delta,sd):
    return sd*math.sqrt(2/math.pi)*np.exp(-.5*(delta/sd)**2)+delta*(2*ndtr(delta/sd)-1)


def crps(y,parameters):
    w,mu,sd=parameters
    first=(w*normal_absolute(y[...,None]-mu,sd)).sum(-1)
    pair=normal_absolute(mu[..., :,None]-mu[...,None,:],np.sqrt(sd[..., :,None]**2+sd[...,None,:]**2))
    return first-.5*(w[..., :,None]*w[...,None,:]*pair).sum((-2,-1))


def lawful_rows(data,j):
    allowed=np.isin(data["role"],["fit","issuer_validation"])&data["target_mask"][:,j]
    ids=np.flatnonzero(allowed)
    dates,inverse,count=np.unique(data["issue"][ids],return_inverse=True,return_counts=True)
    if len(dates)<63:raise ValueError("Fewer than 63 matured calibration dates")
    weight=1/(len(dates)*count[inverse])
    return ids,weight,len(dates)


def fit_mean(data,jepa,pca):
    w,mu,sd=[np.asarray(v,float) for v in jepa]
    jmean=(w*mu).sum(-1)
    pmean=(np.asarray(pca[0])*np.asarray(pca[1])).sum(-1)
    alpha,records=[],[]
    for j,h in enumerate((1,5,20)):
        ids,weights,dates=lawful_rows(data,j)
        offset=mu[ids,j]-jmean[ids,j,None]
        difference=jmean[ids,j]-pmean[ids,j]
        y=data["target"][ids,j]
        def derivative(a):
            location=offset+(pmean[ids,j]+a*difference)[:,None]
            gradient=(w[ids,j]*(2*ndtr((location-y[:,None])/sd[ids,j])-1)).sum(-1)*difference
            return float(weights@gradient)
        left,right=derivative(0.),derivative(1.)
        chosen=0. if left>=0 else (1. if right<=0 else float(brentq(derivative,0.,1.,xtol=1e-10)))
        alpha.append(chosen)
        records.append({"horizon":h,"alpha":chosen,"dates":dates,"rows":len(ids),
                        "derivative_at_zero":left,"derivative_at_one":right,"boundary":chosen in (0.,1.)})
    return np.asarray(alpha),records


def fit_scale(data,parameters):
    result,records=[],[]
    for j,h in enumerate((1,5,20)):
        ids,weights,dates=lawful_rows(data,j)
        w,mu,sd=[np.asarray(a[ids,j],float) for a in parameters]
        y=data["target"][ids,j,None]
        def loss(multiplier):
            scale=sd*multiplier
            return float(weights@(-logsumexp(np.log(w)-np.log(scale)-.5*np.log(2*np.pi)-.5*((y-mu)/scale)**2,axis=-1)))
        optimum=minimize_scalar(loss,bounds=(.5,3.),method="bounded",options={"xatol":1e-7})
        chosen=min([.5,1.,3.,float(optimum.x)],key=loss)
        result.append(chosen)
        records.append({"horizon":h,"scale":chosen,"dates":dates,"rows":len(ids),"NLL":loss(chosen),"boundary":chosen in (.5,3.)})
    return np.asarray(result),records


def scaled(parameters,factors):
    return parameters[:2]+(parameters[2]*np.asarray(factors)[None,:,None],)
