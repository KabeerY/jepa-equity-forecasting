"""Prequalification construct controls; no finite-sample promotion from oracles."""
from dataclasses import replace
import numpy as np
from .common import M6,V2,read,save,utc
from .changepoint import Profile,response_evidence,global_lower_bounds,GRID


def run():
    q=np.asarray(read(V2/"query_bank.json")["queries"])
    scale=.012
    old=Profile(np.zeros((8,10)),np.tile(np.eye(10)[None]*1e-16,(8,1,1)),
                np.full(8,np.log(scale)),np.full(8,1e-14),np.ones(8),np.full(8,1e6),np.ones(8,bool))
    cases={"stable":([],1,0.),"issuer_slope":([0],1,.0045),"issuer_slope_negative":([0],1,-.0045),
           "issuer_slope_100_times":([0],1,.45),"sector_slope":([0,1,2],1,.0045),
           "common_slope":(list(range(8)),1,.0045),"intercept":([0],0,.0045)}
    records={}
    for name,(issuers,coordinate,effect) in cases.items():
        mean=old.mean.copy();mean[issuers,coordinate]=effect
        evidence=response_evidence(replace(old,mean=mean),old,q,scale)
        changed=name not in ("stable","common_slope")
        assert (evidence["score"][0]>=.99)==changed,name
        records[name]={"old_score":evidence["old_score"],"new_score":evidence["score"],
                       "lower_bounds":evidence["global_RMS_lower_bounds"]}
    delta=np.linspace(-.006,.006,len(q));se=np.full(len(q),1e-5);support=np.ones(len(q),bool)
    original=global_lower_bounds(delta,se,support,1000,1.,scale)
    negative=global_lower_bounds(-delta,se,support,1000,1.,scale)
    scaled=global_lower_bounds(7*delta,7*se,support,1000,1.,7*scale)
    perm=np.random.default_rng(171177).permutation(len(q))
    permuted=global_lower_bounds(delta[perm],se[perm],support[perm],1000,1.,scale)
    np.testing.assert_allclose(original[1],negative[1],atol=1e-15)
    np.testing.assert_allclose(original[1],scaled[1]/7,atol=1e-15)
    np.testing.assert_allclose(original[1],permuted[1],atol=1e-15)
    assert original[0]==scaled[0]==negative[0]==permuted[0]
    mean=old.mean.copy();mean[0,1]=.0045
    base_evidence=response_evidence(replace(old,mean=mean),old,q,scale)
    coordinate_scale=np.array([1.,2.,1.,1.,4.,1.,1.,2.,2.,1.])
    transformed_q=q.copy();transformed_q[:,0]*=2
    transformed_old=replace(old,mean=old.mean/coordinate_scale,
        covariance=old.covariance/coordinate_scale[None,:,None]/coordinate_scale[None,None,:])
    transformed_current=replace(transformed_old,mean=mean/coordinate_scale)
    transformed=response_evidence(transformed_current,transformed_old,transformed_q,scale)
    np.testing.assert_allclose(base_evidence["response_curve_specific"],transformed["response_curve_specific"],atol=1e-15)
    np.testing.assert_allclose(base_evidence["global_RMS_lower_bounds"],transformed["global_RMS_lower_bounds"],atol=1e-15)
    unsupported=np.zeros(len(q),bool);unsupported[:20]=True
    score,lower,_=global_lower_bounds(np.full(len(q),.0045),np.zeros(len(q)),unsupported,1000,1.,scale)
    np.testing.assert_allclose(lower,.0045*np.sqrt(20/len(q)))
    assert global_lower_bounds(np.zeros(len(q)),np.full(len(q),.1),support,10,1.,scale)[0]==0
    assert global_lower_bounds(np.full(len(q),.0045),np.full(len(q),.1),support,10,1.,scale)[0]==0
    # Missing directions cannot manufacture a stable decision or effect evidence.
    assert global_lower_bounds(np.full(len(q),1e5),np.full(len(q),.1),np.zeros(len(q),bool),10,1.,scale)[0]==0
    noisy=response_evidence(replace(old,mean=mean,covariance=old.covariance+np.eye(10)[None]*.02),old,q,scale)
    assert noisy["score"][0]==0
    assert noisy["old_score"][1]==noisy["score"][1]
    save(M6/"GLOBAL_CONSTRUCTS.json",{"at":utc(),"seven_oracles":records,"sign_scale_query_permutation":True,
         "unsupported_fixed_denominator":True,"high_uncertainty_and_bias_not_declared_certain":True,
         "risk_channel_unchanged":True,"same_full_covariance_estimator":True,
         "equivalent_coefficient_coordinate_scaling":True,
         "biased_overconfident_estimate_can_still_false_alert":base_evidence["score"][0]>=.99,
         "working_marginal_uncertainty_not_empirically_guaranteed":True,
         "finite_sample_or_economic_identity_qualification":False})


if __name__=="__main__":run()
