from __future__ import annotations

import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.linalg import eigh
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config/modeling/portfolio_dependence_2026-11-30_v3.json"


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def cast(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=cast, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""): h.update(b)
    return h.hexdigest()


def rng(*parts):
    b = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(np.frombuffer(b, dtype=np.uint32))


def nanmean(a, axis=0):
    n = np.isfinite(a).sum(axis=axis)
    return np.nansum(a, axis=axis) / np.maximum(n, 1)


def paircorr(x, minimum=30):
    good = np.isfinite(x).astype(float)
    z = np.nan_to_num(x)
    n = good.T @ good
    sums = z.T @ good
    cov = z.T @ z - sums * sums.T / np.maximum(n, 1)
    ss = (z*z).T @ good - sums*sums/np.maximum(n, 1)
    corr = cov / np.sqrt(np.maximum(ss*ss.T, 1e-20))
    corr[n < minimum] = 0
    corr = np.clip(corr, -1, 1)
    np.fill_diagonal(corr, 1)
    return corr


class Archive:
    """Sequential issue-time reader. Derived history never contains a future row.

    `outcome` alone opens the next close; callers must first persist a receipt.
    The 2021 gap resets EWMA, eligibility and every rolling statistic.
    """
    def __init__(self, config=None, cap="2026-08-27"):
        self.cfg = config or read(CONFIG)
        self.path = ROOT / self.cfg["source"]
        self.meta = read(self.path / "source.json")
        self.dates = np.asarray(self.meta["sessions"])
        self.segment = np.asarray(self.meta["segment"])
        self.ciks = np.asarray(self.meta["ciks"])
        self.roles = np.asarray(self.meta["issuer_split"])
        self.tickers = np.asarray(self.meta["tickers"])
        self.canonical = np.zeros(len(self.ciks), bool)
        self.canonical[np.unique(self.ciks, return_index=True)[1]] = True
        self.close = np.load(self.path / "close.npy", mmap_mode="r")
        self.unsafe = np.load(self.path / "unsafe_transition.npy", mmap_mode="r")
        self.context = np.load(self.path / "context.npy", mmap_mode="r")
        self.cap = cap
        self.t = -1
        self.start = 0
        self.var = np.full(len(self.ciks), .02**2)
        self.returns = np.full(self.close.shape, np.nan)
        self.standard = np.full(self.close.shape, np.nan)
        self.sigma = np.full(self.close.shape, np.nan)
        self.eligible = np.zeros(self.close.shape, bool)
        self.market = np.full(len(self.dates), np.nan)
        self.breadth = np.full(len(self.dates), np.nan)
        self.dispersion = np.full(len(self.dates), np.nan)

    def advance(self, t):
        assert t >= self.t and self.dates[t] <= self.cap
        for j in range(self.t + 1, t + 1):
            if j == 0 or self.segment[j] != self.segment[j-1]:
                self.start = j
                self.var[:] = self.cfg["ewma_initial_sigma"]**2
            else:
                prev, now = np.asarray(self.close[j-1]), np.asarray(self.close[j])
                ok = (prev > 0) & (now > 0) & np.isfinite(prev) & np.isfinite(now) & ~self.unsafe[j]
                r = np.full(len(prev), np.nan)
                r[ok] = np.log(now[ok]/prev[ok])
                self.returns[j] = r
                self.standard[j] = r / np.maximum(np.sqrt(self.var), self.cfg["vol_floor"])
                self.var = np.where(ok, self.cfg["ewma_decay"]*self.var + (1-self.cfg["ewma_decay"])*np.nan_to_num(r)**2, self.var)
            self.sigma[j] = np.maximum(np.sqrt(self.var), self.cfg["vol_floor"])
            if j - self.start >= 252:
                enough = np.isfinite(self.returns[j-251:j+1]).sum(0) >= int(np.ceil(.9*252))
                self.eligible[j] = enough & self.canonical & (self.close[j] > 0) & np.isfinite(self.close[j])
            fit = self.eligible[j] & (self.roles == "fit")
            use = fit & np.isfinite(self.returns[j])
            if use.sum() >= 8:
                self.market[j] = np.expm1(self.returns[j, use]).mean()
                self.breadth[j] = (self.returns[j, use] > 0).mean()
                self.dispersion[j] = np.subtract(*np.quantile(self.standard[j, use], [.75, .25]))
        self.t = t
        self.start = int(np.flatnonzero(self.segment[:t+1] == self.segment[t])[0])

    def ids(self, role):
        return np.flatnonzero(self.eligible[self.t] & (self.roles == role))

    def features(self):
        t = self.t
        recent=slice(max(self.start,t-19),t+1)
        if t-self.start<19 or not all(np.isfinite(v[recent]).sum()==20 for v in [self.market,self.breadth,self.dispersion]):
            raise ValueError('insufficient_portable_state_history')
        lo = max(self.start, t-62)
        ids = self.ids("fit")
        corr = paircorr(self.standard[lo:t+1, ids])
        off = ~np.eye(len(ids), dtype=bool)
        f = np.array([np.nanstd(self.market[max(self.start,t-19):t+1], ddof=1),
                      nanmean(self.breadth[max(self.start,t-19):t+1]),
                      nanmean(self.dispersion[max(self.start,t-19):t+1]),
                      corr[off].mean() if off.any() else 0])
        context = np.asarray(self.context[t, [7,2]], float)
        mask = np.isfinite(context)
        return np.r_[f, np.where(mask, context, 0), mask.astype(float)]

    def outcome(self, t, ids, receipt):
        assert t == self.t and Path(receipt).exists(), "Holdings/forecast receipt must precede future outcome access"
        if t+1 >= len(self.dates) or self.segment[t] != self.segment[t+1]:
            return np.full(len(ids), np.nan)
        assert self.dates[t+1] <= self.cap
        a, b = self.close[t,ids], self.close[t+1,ids]
        good = np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)&~self.unsafe[t+1,ids]
        return np.where(good, b/a-1, np.nan)


def pca_latent(a, ids, random):
    t, cfg = a.t, a.cfg
    lo = max(a.start, t-cfg["dependence_window"]+1)
    fit = a.ids("fit")
    allz = a.standard[lo:t+1]
    hist = allz[:,fit]
    usable = np.isfinite(hist).sum(1) >= np.ceil(cfg["common_row_fraction"]*len(fit))
    ncommon = int(usable.sum())
    if ncommon < cfg["factor_min_sessions"] or len(fit) < cfg["factors"]:
        raise ValueError("insufficient_common_factor_history")
    x = hist[usable]
    center = nanmean(x)
    xc = np.nan_to_num(x-center)
    cov = xc.T@xc / max(len(xc)-1,1)
    vals, vecs = eigh(cov, subset_by_index=[len(fit)-4, len(fit)-1], check_finite=False)
    for k in range(4):
        j = np.argmax(np.abs(vecs[:,k]))
        if vecs[j,k] < 0: vecs[:,k] *= -1
    factor = xc@vecs
    fcov = np.cov(factor,rowvar=False)
    zz = allz[usable][:,ids]
    load = np.zeros((len(ids),4))
    resid = np.maximum(nanmean((zz-nanmean(zz))**2),1e-8)
    fallback = 0
    for j in range(len(ids)):
        good = np.isfinite(zz[:,j])
        if good.sum() < cfg["exposure_min_sessions"]:
            fallback += 1
            continue
        design = np.c_[np.ones(good.sum()),factor[good]]
        coef = np.linalg.lstsq(design,zz[good,j],rcond=None)[0]
        load[j] = coef[1:]
        resid[j] = max(np.mean((zz[good,j]-design@coef)**2),1e-8)
    facvar = np.einsum("ij,jk,ik->i",load,fcov,load)
    diagonal = resid + cfg["diagonal_shrinkage"]*facvar
    chol = np.linalg.cholesky(fcov + np.eye(4)*1e-10)
    z = np.sqrt(1-cfg["diagonal_shrinkage"])*(random.normal(size=(cfg['samples'],4))@chol.T@load.T)
    z += random.normal(size=z.shape)*np.sqrt(diagonal)
    z /= np.sqrt(np.maximum(facvar+resid,1e-8))
    z /= np.sqrt(random.chisquare(cfg["student_df"],size=(len(z),1))/cfg["student_df"])
    return z,{"common_sessions":ncommon,"factor_imputed_fraction":float((~np.isfinite(x)).mean()),"exposure_fallback_names":fallback}


def couple(grid, latent):
    order = np.argsort(latent,axis=0,kind="stable")
    out = np.empty_like(grid)
    np.put_along_axis(out,order,grid,axis=0)
    np.testing.assert_array_equal(np.sort(out,axis=0),grid)
    return out


def donor_latent(a, ids, donors, baseline, kind, random):
    cfg = a.cfg
    if len(donors) < cfg["donor_min_sessions"]:
        return baseline.copy(), {"copy_p0":True,"donors":len(donors),"missing_fraction":1.,"distinct_sampled":0,"effective_sampled":0.}
    data = a.standard[donors][:,ids]
    ranks = np.full_like(data,np.nan)
    for j in range(len(ids)):
        ok = np.isfinite(data[:,j])
        ranks[ok,j] = (rankdata(data[ok,j],method="average")-.5)/max(ok.sum(),1)
    selected = random.integers(len(donors),size=cfg["samples"])
    scores = ranks[selected]
    missing = ~np.isfinite(scores)
    p0rank = (np.argsort(np.argsort(baseline,axis=0),axis=0)+.5)/len(baseline)
    scores[missing] = p0rank[missing]
    # Noise is far smaller than rank spacing and independent across names.
    scores += random.uniform(-1e-10,1e-10,size=scores.shape)
    counts = np.bincount(selected,minlength=len(donors))
    return scores,{"copy_p0":False,"donors":len(donors),"missing_fraction":float(missing.mean()),"distinct_sampled":int((counts>0).sum()),"effective_sampled":float(len(selected)**2/(counts@counts))}


def panel(a,role):
    ids = a.ids(role)
    if len(ids) < 8: raise ValueError("insufficient_eligible_names")
    t, cfg, date = a.t,a.cfg,str(a.dates[a.t])
    lo = max(a.start,t-251)
    hist = a.standard[lo:t+1,ids]
    if np.any(np.isfinite(hist).sum(0) < np.ceil(.9*252)):
        raise ValueError("insufficient_marginal_history")
    q = (np.arange(cfg["samples"])+.5)/cfg["samples"]
    grid = np.expm1(np.nanquantile(hist,q,axis=0)*a.sigma[t,ids])
    z, support = pca_latent(a,ids,rng(cfg['namespaces']['panel'],date,role,"P0"))
    lower = max(a.start,t-503)
    days = np.arange(lower,t+1)
    md, dd = a.market[days],a.dispersion[days]
    finite = np.isfinite(md)&np.isfinite(dd)
    good = days[finite]
    fall = good[md[finite] <= np.quantile(md[finite],.2)] if len(good) else good
    disp = good[dd[finite] >= np.quantile(dd[finite],.8)] if len(good) else good
    zs=[z]; infos=[]
    for k,donors in enumerate([fall,disp,good],1):
        zk,info=donor_latent(a,ids,donors,z,k,rng(cfg['namespaces']['panel'],date,role,k))
        zs.append(zk);infos.append(info)
    panels=np.stack([couple(grid,zk) for zk in zs])
    # Equal component marginals imply equality for *all* simplex weights, ties included.
    assert np.array_equal(np.sort(panels,axis=1),np.broadcast_to(grid,panels.shape))
    corr=paircorr(a.standard[max(a.start,t-62):t+1,ids])
    rm=a.market[lo:t+1]
    rr=a.returns[lo:t+1,ids]
    beta=np.zeros(len(ids));betafallback=0
    for j in range(len(ids)):
        ok=np.isfinite(rm)&np.isfinite(rr[:,j])
        if ok.sum()>=60 and np.var(rm[ok])>1e-12:
            beta[j]=np.cov(rm[ok],rr[ok,j],ddof=0)[0,1]/np.var(rm[ok])
        else: betafallback+=1
    support.update({"date":date,"role":role,"eligible_names":len(ids),"donor_overlap":len(np.intersect1d(fall,disp)),"conditional":infos,"beta_fallback_names":betafallback,
                    "history_start":str(a.dates[lower]),"history_end":date,"marginals_exact":True})
    return {"ids":ids,"grid":grid,"panels":panels,"corr":corr,"beta":beta,"sigma":a.sigma[t,ids],"features":a.features(),"support":support}


def holding_hash(ids, weights):
    chosen=np.flatnonzero(weights)
    pairs=sorted((int(ids[j]),float(weights[j])) for j in chosen)
    return hashlib.sha256(json.dumps(pairs,separators=(",",":")).encode()).hexdigest()


def queries(p, date, phase, cfg):
    random=rng(cfg['namespaces'][phase],date,"queries")
    n=len(p['ids'])
    ns=cfg['candidate_spreads'] if phase=='train' else cfg['exam_spreads']
    nb=cfg['candidate_baskets'] if phase=='train' else cfg['exam_baskets']
    weights=[];hashes=[];seen=set()
    for _ in range(ns):
        while True:
            names=random.choice(n,8,replace=False)
            names=names[np.argsort(p['beta'][names],kind='stable')]
            flips=random.integers(2,size=4)
            longs=names[2*np.arange(4)+flips]; shorts=names[2*np.arange(4)+1-flips]
            w=np.zeros(n);w[longs]=.125;w[shorts]=-.125
            h,op=holding_hash(p['ids'],w),holding_hash(p['ids'],-w)
            if h not in seen and op not in seen: break
        seen.update([h,op]);weights.extend([w,-w]);hashes.extend([h,op])
    for _ in range(nb):
        while True:
            w=np.zeros(n);w[random.choice(n,8,replace=False)]=.125
            h=holding_hash(p['ids'],w)
            if h not in seen:break
        seen.add(h);weights.append(w);hashes.append(h)
    weights=np.asarray(weights)
    assert np.allclose(np.abs(weights).sum(1),1)
    assert np.allclose(weights[:2*ns].sum(1),0)
    return weights,hashes,ns


def project(p,w):
    return np.einsum("ksn,qn->kqs",p['panels'],w,optimize=True)


def ranker_features(p,w,forecasts):
    rows=[]
    for j,wi in enumerate(w):
        plus=np.flatnonzero(wi>0);minus=np.flatnonzero(wi<0)
        def within(ii):
            if len(ii)<2:return 0.
            mat=p['corr'][np.ix_(ii,ii)]
            return mat[~np.eye(len(ii),dtype=bool)].mean()
        scale=max(np.std(forecasts[0,j]),1e-4)
        traits=np.array([p['sigma'][plus].mean()-(p['sigma'][minus].mean() if len(minus) else 0),wi@p['beta'],within(plus),within(minus),
                         p['corr'][np.ix_(plus,minus)].mean() if len(minus) else 0,np.std(forecasts[1,j])/scale,np.std(forecasts[2,j])/scale])
        f=p['features'][:4]
        rows.append(np.r_[f,traits,np.outer(traits,f).ravel()])
    return np.asarray(rows)


def score_coeff(z,y,c,s):
    """Exact interval integral, all components, with a common threshold/scale."""
    k,m=z.shape
    sortedz=np.sort(z,axis=1)
    edges=np.unique(np.r_[z[z<c],min(y,c),c])
    if len(edges)<2:return np.zeros((k,k)),np.zeros(k),0.
    left=edges[:-1];dx=np.diff(edges)/s
    f=np.stack([np.searchsorted(v,left,side='right')/m for v in sortedz])
    obs=(left>=y).astype(float)
    return (f*dx)@f.T,f@(dx*obs),float(dx@obs)


def weighted_crps(z,mass,y,c=None,s=1.):
    z=np.asarray(z).ravel(); mass=np.asarray(mass).ravel()
    if c is not None:z=np.minimum(z,c);y=min(y,c)
    order=np.argsort(z,kind='stable');z=z[order];mass=mass[order]
    return float((mass@np.abs(z-y)-np.sum(mass*z*(2*np.cumsum(mass)-mass-1)))/s)


def losses(A,b,d,p):
    return np.einsum('...i,...ij,...j->...',p,A,p)-2*np.einsum('...i,...i->...',p,b)+d


def simplex_opt(A,b,components=3):
    """Enumerate faces: exact convex quadratic optimum on a 2/3-simplex."""
    import itertools
    best=None
    for size in range(1,components+1):
        for face in itertools.combinations(range(components),size):
            ii=np.array(face)
            aa=A[np.ix_(ii,ii)]
            mat=np.block([[2*aa,np.ones((size,1))],[np.ones((1,size)),np.zeros((1,1))]])
            sol=np.linalg.lstsq(mat,np.r_[2*b[ii],1.],rcond=None)[0][:size]
            if np.any(sol < -1e-8):continue
            p=np.zeros(components);p[ii]=np.maximum(sol,0);p/=p.sum()
            val=p@A[:components,:components]@p-2*p@b[:components]
            if best is None or val<best[0]:best=(val,p)
    return best[1]
