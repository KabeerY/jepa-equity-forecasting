"""Scientific invariants for the new campaign, independent of its learned weights."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .core import *
from .run import Ranker, selection_indices, bootstrap


class ContractTests(unittest.TestCase):
    def test_exact_score_vs_independent_energy_and_ties(self):
        random=rng('testscore')
        for _ in range(12):
            z=np.round(random.normal(size=(4,31)),1)
            p=random.dirichlet(np.ones(4));y=random.normal();c=-.5;s=.7
            A,b,d=score_coeff(z,y,c,s)
            direct=weighted_crps(z,np.repeat(p/31,31),y,c,s)
            self.assertAlmostEqual(float(losses(A,b,d,p)),direct,places=12)
            self.assertGreaterEqual(np.linalg.eigvalsh(A).min(),-1e-10)

    def test_full_cdf_marginals_under_nontrivial_mixtures(self):
        grid=np.sort(np.round(rng('grid').normal(size=(1024,7)),1),axis=0)
        panels=np.stack([couple(grid,rng('latent',k).normal(size=grid.shape)) for k in range(4)])
        for p in [np.array([.13,.28,.39,.20]),np.array([0,.44,0,.56])]:
            for j in range(7):
                values=np.unique(grid[:,j])
                baseline=np.searchsorted(grid[:,j],values,side='right')/1024
                mixture=sum(pk*np.searchsorted(np.sort(panels[k,:,j]),values,side='right')/1024 for k,pk in enumerate(p))
                np.testing.assert_allclose(mixture,baseline,atol=2e-16)

    def test_asof_invariance_to_future_closes_and_unsafe_outcomes(self):
        a=Archive(cap='2013-01-04');t=int(np.searchsorted(a.dates,'2013-01-02'));a.advance(t)
        before=a.eligible[t].copy();sigma=a.sigma[t].copy();f=a.features()
        # Future source mutations cannot touch derived eligibility/history.
        close=np.full(a.close.shape,123.);unsafe=np.ones(a.unsafe.shape,bool)
        close[:t+1]=a.close[:t+1];unsafe[:t+1]=a.unsafe[:t+1]
        other=Archive(cap='2013-01-04');other.close=close;other.unsafe=unsafe;other.advance(t)
        np.testing.assert_array_equal(other.eligible[t],before);np.testing.assert_array_equal(other.sigma[t],sigma);np.testing.assert_array_equal(other.features(),f)
        a.close=close;a.unsafe=unsafe
        with tempfile.TemporaryDirectory() as td:
            receipt=Path(td)/'receipt.json'
            with self.assertRaises(AssertionError):a.outcome(t,a.ids('fit'),receipt)
            receipt.write_text('{}');self.assertTrue(np.isnan(a.outcome(t,a.ids('fit'),receipt)).all())

    def test_segment_reset_and_cap(self):
        a=Archive(cap='2022-01-10');t=int(np.searchsorted(a.dates,'2022-01-03'));a.advance(t)
        self.assertFalse(a.eligible[t].any());self.assertTrue(np.isnan(a.returns[t]).all())
        self.assertTrue(np.all(a.sigma[t]==.02));self.assertTrue(np.isnan(a.returns[t+1:]).all())
        with self.assertRaises(AssertionError):a.advance(int(np.searchsorted(a.dates,'2023-01-03')))

    def test_portable_state_requires_complete_twenty_day_history(self):
        a=Archive(cap='2011-02-01');t=int(np.searchsorted(a.dates,'2011-01-03'));a.advance(t)
        with self.assertRaisesRegex(ValueError,'portable_state'):a.features()
        a.advance(int(np.searchsorted(a.dates,'2011-02-01')))
        self.assertTrue(np.isfinite(a.features()).all())

    def test_query_banks_budget_and_reproducibility(self):
        a=Archive(cap='2013-01-02');t=int(np.searchsorted(a.dates,'2013-01-02'));a.advance(t);p=panel(a,'fit')
        w,h,n=queries(p,str(a.dates[t]),'train',a.cfg)
        v,g,m=queries(p,str(a.dates[t]),'validation',a.cfg)
        self.assertFalse(set(h)&set(g));self.assertEqual(len(h),len(set(h)))
        np.testing.assert_array_equal(w[0:2*n:2],-w[1:2*n:2])
        sel=selection_indices(n,np.arange(2*n),str(a.dates[t]),a.cfg)
        self.assertTrue(all(len(s)==40 for s in sel))
        self.assertGreaterEqual(len(set(sel[0][:32])&set(sel[1][:32])),16)
        np.testing.assert_array_equal(sel[0][-8:],sel[1][-8:])
        self.assertEqual(p['panels'].shape,(4,1024,len(p['ids'])))

    def test_ranker_cannot_learn_current_year(self):
        r=Ranker();x=rng('ridge').normal(size=(256,39));y=x[:,0]+.1
        r.add(x,y,2012);r.fit(2012);self.assertIsNone(r.coef)
        r.fit(2013);p=r.predict(x);self.assertGreater(np.corrcoef(p,y)[0,1],.99)
        old=p.copy();r.add(x,np.full(len(y),1e9),2013);r.fit(2013);np.testing.assert_array_equal(old,r.predict(x))
        self.assertLess(r.record()['max_training_year'],2013)

    def test_simplex_optimum_and_block_masks(self):
        A=np.eye(3);b=np.array([.1,.3,.4]);p=simplex_opt(A,b)
        self.assertAlmostEqual(p.sum(),1);self.assertTrue((p>=0).all())
        grid=rng('simplex').dirichlet(np.ones(3),size=5000)
        self.assertLessEqual(p@A@p-2*p@b,np.min(np.einsum('bi,ij,bj->b',grid,A,grid)-2*grid@b)+1e-12)
        a=np.ones((160,3));b=np.ones_like(a)*2;a[40:44]=np.nan;b[40:44]=np.nan
        np.testing.assert_allclose(bootstrap(a,b,63,50,1),[50,50])


if __name__=='__main__':unittest.main()
