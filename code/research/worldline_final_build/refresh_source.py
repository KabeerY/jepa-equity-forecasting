"""Causal extension of the admitted R view; fail closed on unit discontinuity."""
from __future__ import annotations

from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

from .common import BUILD, PROJECT, SOURCE, read, save, sha, utc

DESTINATION = BUILD / "refreshed_source"


def main():
    from exchange_calendars import get_calendar
    from information_expansion.panel import physical_view,segments,fact_cube

    if (DESTINATION / "manifest.json").exists():
        return
    folder = BUILD / "refresh"
    download = read(folder / "DOWNLOAD_COMPLETE.json")
    old = read(SOURCE / "manifest.json")
    old_end = old["sessions"][-1]
    incoming = pd.concat([pd.read_parquet(p) for p in sorted(folder.glob("batch_*.parquet"))],ignore_index=True)
    incoming.date = pd.to_datetime(incoming.date)
    incoming = incoming.drop_duplicates(["date","ticker"],keep="last")
    reserve_filter = [[("date","<",pd.Timestamp("2021-01-01"))],
                      [("date",">=",pd.Timestamp("2022-01-01"))]]
    stocks = pd.read_parquet(PROJECT / "data/processed/prices/sp500_stocks.parquet",filters=reserve_filter)
    market = pd.read_parquet(PROJECT / "data/processed/prices/market_context.parquet",filters=reserve_filter)
    for frame in (stocks,market):
        frame.date = pd.to_datetime(frame.date)
    cached = pd.concat([stocks,market],ignore_index=True)
    cached = cached[cached.date <= old_end].drop_duplicates(["date","ticker"])
    overlap = cached.merge(incoming,on=["date","ticker"],suffixes=("_old","_new"))
    admitted,excluded,audits = [],[],{}
    required_market = ["SPY","TLT","HYG","LQD"]
    for ticker in old["tickers"]+required_market+["^VIX","^VIX3M"]:
        rows = overlap[overlap.ticker==ticker]
        quality = len(rows) >= 10
        maximum = {}
        for field in ("open","high","low","close"):
            a,b = rows[field+"_old"].to_numpy(float),rows[field+"_new"].to_numpy(float)
            good = np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
            relative = np.abs(b[good]/a[good]-1)
            maximum[field] = float(relative.max()) if len(relative) else None
            quality &= bool(len(relative)>=10 and relative.max()<=1e-4)
        audits[ticker] = {"overlap_rows":len(rows),"maximum_price_relative_change":maximum,"admitted":quality}
        (admitted if quality else excluded).append(ticker)
    if not set(required_market).issubset(admitted):
        raise ValueError("Market driver continuity failed; use dated snapshot fallback")
    tail = incoming[(incoming.date>old_end)&incoming.ticker.isin(admitted)].copy()
    merged = pd.concat([cached,tail],ignore_index=True).drop_duplicates(["date","ticker"],keep="first")
    calendar = get_calendar("XNYS")
    sessions = np.asarray([t.strftime("%Y-%m-%d") for t in calendar.sessions_in_range(old["sessions"][0],download["last_completed_session"])
                           if t.year!=2021])
    assert list(sessions[:len(old["sessions"])]) == old["sessions"]
    grid,parts = pd.to_datetime(sessions),segments(sessions)
    tickers = old["tickers"]

    def pivot(field,names):
        return merged.pivot(index="date",columns="ticker",values=field).reindex(index=grid,columns=names).to_numpy(float)

    prices = {k:pivot(k,tickers) for k in ("open","high","low","close","volume")}
    splits = pivot("stock_splits",tickers)
    prices["splits"] = np.where(np.isfinite(splits)&(splits>0),splits,1)
    repair = read(PROJECT / "artifacts/research/response_student_usefulness_2026-11-15_v1/data_quality_audit/repaired/admission.json")
    patched = np.isin(sessions,repair["patched_dates"])
    mn = tickers.index("MNST")
    for field in ("open","high","low","close"):
        prices[field][patched,mn] *= 2
    prices["volume"][patched,mn] /= 2
    old_length = len(old["sessions"])
    np.testing.assert_array_equal(prices["close"][:old_length],np.load(SOURCE / "close.npy",mmap_mode="r"))
    m = pivot("close",required_market)
    f,log_f = np.full((len(sessions),3),np.nan),np.full((len(sessions),3),np.nan)
    for ids in parts:
        returns = pd.DataFrame(m[ids]).pct_change(fill_method=None).to_numpy()
        f[ids] = np.column_stack((returns[:,0],returns[:,1],returns[:,2]-returns[:,3]))
        with np.errstate(invalid="ignore",divide="ignore"):
            log_f[ids] = np.column_stack((np.log1p(returns[:,0]),np.log1p(returns[:,1]),
                                         np.log1p(returns[:,2])-np.log1p(returns[:,3])))
    np.testing.assert_allclose(log_f[:old_length].astype(np.float32),np.load(SOURCE / "log_drivers.npy"),atol=1e-8,rtol=1e-6,equal_nan=True)
    base = PROJECT / "artifacts/research/information_expansion_2026-11-14_v1"
    unit = read(base / "dollar_volume_units.json")
    allowed_volume = {r["ticker"] for r in unit["securities"] if r["private_proxy_admitted"]}
    volume_mask = np.array([t in allowed_volume for t in tickers])
    first = physical_view(prices,f,parts,volume_mask)
    unsafe = np.zeros(prices["close"].shape,bool)
    unsafe[:old_length] = np.load(SOURCE / "unsafe_transition.npy")
    action_audit = []
    for t,j in zip(*np.where((prices["splits"]!=1)&(np.arange(len(sessions))[:,None]>=old_length)),strict=True):
        ratio = prices["splits"][t,j]
        pair = prices["close"][t-1:t+1,j]
        if np.isfinite(pair).all() and (pair>0).all():
            move = np.log(pair[1]/pair[0])
            flag = min(abs(move-np.log(ratio)),abs(move+np.log(ratio)))<.08 and abs(move)>.2
            unsafe[t,j] = flag
            action_audit.append({"ticker":tickers[j],"session":str(sessions[t]),"split_ratio":ratio,"unsafe":flag})
    returns = first[2].copy()
    returns[unsafe] = np.nan
    fixed = physical_view(prices,f,parts,volume_mask,capital_returns=returns)
    stock = np.full((len(sessions),len(tickers),13),np.nan,np.float32)
    stock[...,:12] = fixed[0]
    stock[unsafe,11] = np.nan
    np.testing.assert_allclose(stock[:old_length,:,:12],np.load(SOURCE / "stock.npy",mmap_mode="r")[...,:12],
                               rtol=2e-6,atol=2e-7,equal_nan=True)
    stock[:old_length] = np.load(SOURCE / "stock.npy",mmap_mode="r")
    context = np.full((len(sessions),40),np.nan,np.float32)
    context[:,:6] = fixed[1]
    np.testing.assert_allclose(context[:old_length,:6],np.load(SOURCE / "context.npy",mmap_mode="r")[:,:6],rtol=2e-6,atol=2e-7,equal_nan=True)
    # New VIX values require the existing primary-source cross-check rule.
    vix_audit = {}
    checked = {}
    for symbol,index in (("^VIX","VIX"),("^VIX3M","VIX3M")):
        url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{index}_History.csv"
        path = folder / f"{index}_primary.csv"
        try:
            if not path.exists():
                request = urllib.request.Request(url,headers={"User-Agent":"WORLDLINE academic data verification"})
                with urllib.request.urlopen(request,timeout=20) as response:
                    path.write_bytes(response.read())
            primary = pd.read_csv(path,dtype=str)
            primary.columns = [str(c).strip().upper() for c in primary.columns]
            primary["DATE"] = pd.to_datetime(primary.DATE)
            primary = primary[primary.DATE.dt.year!=2021].copy()
            primary["CLOSE"] = pd.to_numeric(primary.CLOSE,errors="coerce")
            b = primary.set_index("DATE")["CLOSE"].reindex(grid).to_numpy(float)
            a = pivot("close",[symbol])[:,0]
            match = np.isfinite(a)&np.isfinite(b)&(a>0)&(np.abs(a-b)<=np.maximum(.05,.01*b))
            checked[symbol] = np.where(match,a,np.nan)
            vix_audit[symbol] = {"new_matches":int(match[old_length:].sum()),"source":url,"sha256":sha(path)}
        except Exception as error:
            checked[symbol] = np.full(len(sessions),np.nan)
            vix_audit[symbol] = {"status":"unverified_new_values_masked","error_type":type(error).__name__}
    context[:,6] = np.log(checked["^VIX"])
    context[:,7] = np.log(checked["^VIX3M"]/checked["^VIX"])
    context[:old_length] = np.load(SOURCE / "context.npy",mmap_mode="r")
    facts,pub,period,evidence,records = fact_cube(sessions,old["ciks"],read(base / "fact_events.json"))
    fact_values = np.full((len(sessions),len(tickers),12),np.nan,np.float32)
    fact_pub = np.full(fact_values.shape,9999,np.uint16)
    fact_period = np.full_like(fact_pub,9999)
    for target,new,name in ((fact_values,facts,"facts"),(fact_pub,pub,"facts_publication_age"),
                             (fact_period,period,"facts_period_age")):
        target[...,:8] = new
        original = np.load(SOURCE / (name+".npy"),mmap_mode="r")
        np.testing.assert_allclose(target[:old_length,:,:8],original[...,:8],atol=0,rtol=0,equal_nan=True)
        target[:old_length] = original
    memory = np.full((len(sessions),len(tickers),4),-1,np.int16)
    memory[:old_length] = np.load(SOURCE / "filing_memory.npy",mmap_mode="r")
    arrays = {"stock":stock,"context":context,"close":prices["close"],"log_drivers":log_f.astype(np.float32),
              "loading_counts":fixed[3],"comparable_volume":fixed[4].astype(np.float32),"unsafe_transition":unsafe,
              "facts":fact_values,"facts_publication_age":fact_pub,"facts_period_age":fact_period,"filing_memory":memory}
    DESTINATION.mkdir(parents=True,exist_ok=True)
    for key,value in arrays.items():
        np.save(DESTINATION / (key+".npy"),value)
    save(DESTINATION / "refresh_audit.json",{"at":utc(),"old_end":old_end,"new_end":str(sessions[-1]),
         "admitted":admitted,"excluded_new_tail":excluded,"overlap":audits,"new_actions":action_audit,"vix":vix_audit,
         "original_R_prefix_reproduced":True,"original_raw_and_artifacts_modified":False,
         "facts_source_latest_available_session":"2026-08-28","facts_refresh":"existing qualified dated events carried with original staleness limits",
         "new_claim_event_completeness":"unproven; comparable-capital proxy retained; no nominal USD promotion"})
    meta = {k:v for k,v in old.items() if k not in ("files","metadata_files","sessions")}
    meta.update(sessions=sessions,created_at=utc(),files={k+".npy":{"sha256":sha(DESTINATION/(k+".npy")),"shape":list(v.shape)} for k,v in arrays.items()},
                metadata_files={"refresh_audit.json":sha(DESTINATION / "refresh_audit.json")},
                source_use="R-only current-constituent modern-vintage capital-price refresh; dated fundamentals with freshness masks",
                refresh_only_R_admitted=True)
    save(DESTINATION / "manifest.json",meta)
    # Reuse the frozen causal physical kernel, in this new namespace only.
    import worldline_final.common as common
    common.SOURCE = DESTINATION
    common.RUN = DESTINATION
    from worldline_final.data import Source,prepare_priors
    prepare_priors(Source())
    save(DESTINATION / "QUALIFIED.json",{"at":utc(),"manifest_sha256":sha(DESTINATION / "manifest.json"),
         "latest_session":str(sessions[-1]),"original_R_prefix_reproduced":True,
         "basis_failures_masked":excluded,"facts_vintage":"dated August cache, carried with age/missingness",
         "primary_vix_crosscheck":vix_audit})


if __name__ == "__main__":
    main()
