"""Append qualified public daily observations to a separate serving snapshot.

Frozen research inputs and weights are never edited. The only features built here
are trailing physical inputs; no target, future packet, fitting or evaluation
module is imported. A failed refresh retains the last admitted snapshot.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from exchange_calendars import get_calendar

ROOT = Path(__file__).resolve().parents[3]
RELEASE = ROOT / "artifacts/research/worldline_final_corrected_2026-11-17_v2/delivery"
RUNTIME = ROOT / "data/runtime/serving"
DRIVERS = ["SPY", "TLT", "HYG", "LQD"]


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def latest_issue_session(now=None):
    """The trained post-close issue clock is 18:00 New York, not intraday."""
    from zoneinfo import ZoneInfo
    now = now or datetime.now(UTC)
    cal = get_calendar("XNYS")
    days = cal.sessions_in_range((now.date()-timedelta(days=14)).isoformat(), now.date().isoformat())
    valid = [s for s in days if datetime.combine(s.date(), datetime.min.time()).replace(
        hour=18, tzinfo=ZoneInfo("America/New_York")).astimezone(UTC) <= now]
    return valid[-1].strftime("%Y-%m-%d")


def base_input():
    reg = json.loads((RELEASE / "registry.json").read_text())
    return RELEASE / reg["models"][reg["aliases"]["jepa"]] / "inputs"


def ewma(values, parts, initial=.02):
    result = np.full_like(values, np.nan, dtype=float)
    decay = 2 ** (-1 / 20)
    for ids in parts:
        num, den = np.full(values.shape[1], 5*initial**2), np.full(values.shape[1], 5.)
        for t in ids:
            good = np.isfinite(values[t])
            num = decay*num + np.where(good, values[t]**2, 0)
            den = decay*den + good
            result[t] = np.sqrt(num / np.maximum(den, 1e-12))
    return result


def download(meta, target, folder):
    import yfinance as yf
    from worldline_api.sources.yahoo import _reshape_download
    yf.set_tz_cache_location(str(RUNTIME / "provider_cache"))
    names = list(meta["tickers"]) + DRIVERS
    start = (pd.Timestamp(meta["sessions"][-1])-pd.Timedelta(days=70)).strftime("%Y-%m-%d")
    end = (pd.Timestamp(target)+pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    frames = []
    chunks = [names[i:i+32] for i in range(0, len(names), 32)]
    for i, batch in enumerate(chunks):
        save(RUNTIME / "refresh_progress.json", {"stage":"download", "progress":round(5+55*i/len(chunks)),
             "message":f"Checking free daily prices: batch {i+1}/{len(chunks)}", "target":target})
        path = folder / f"quotes_{i:02d}.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
        else:
            raw = yf.download(batch, start=start, end=end, auto_adjust=False, actions=True,
                              group_by="ticker", progress=False, threads=6, timeout=12)
            frame, _ = _reshape_download(raw, batch)
            if not frame.empty:
                frame.to_parquet(path, index=False)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise ValueError("Public price source returned no observations")
    return pd.concat(frames, ignore_index=True).drop_duplicates(["date","ticker"])


def primary_vix(index, sessions, folder):
    path = folder / f"{index}_primary.csv"
    url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{index}_History.csv"
    if not path.exists():
        with urlopen(Request(url, headers={"User-Agent":"WORLDLINE academic source check"}), timeout=15) as r:
            path.write_bytes(r.read())
    data = pd.read_csv(path, dtype=str)
    data.columns = data.columns.str.strip().str.upper()
    data["DATE"] = pd.to_datetime(data["DATE"])
    # Filter date text before decoding numerical observations.
    data = data[(data.DATE.dt.year != 2021) & (data.DATE <= sessions[-1])].copy()
    data["CLOSE"] = pd.to_numeric(data.CLOSE, errors="coerce")
    return data.drop_duplicates("DATE").set_index("DATE").CLOSE.reindex(sessions).to_numpy(float)


def build_snapshot(source, meta, incoming, target, folder):
    from information_expansion.panel import physical_view
    from worldline_models.company_features_v3 import _loadings
    arrays = {k:np.load(source / v, mmap_mode="r") for k,v in meta["arrays"].items()}
    old_days = np.asarray(meta["sessions"])
    old_count, n = len(old_days), len(meta["tickers"])
    cal = get_calendar("XNYS")
    new_days = [s.strftime("%Y-%m-%d") for s in cal.sessions_in_range(str(old_days[-1]),target)
                if s.strftime("%Y-%m-%d") > old_days[-1]]
    if not new_days:
        return None
    if len(new_days) > 20:
        raise ValueError("Refresh gap exceeds twenty sessions; keep the dated snapshot")
    incoming = incoming.copy()
    incoming.date = pd.to_datetime(incoming.date).dt.tz_localize(None)
    dates = np.r_[old_days, new_days]
    grid = pd.to_datetime(dates)
    names = meta["tickers"]
    # Prices must agree with the frozen comparable-price basis on >=10 dates.
    admitted, audit = [], {}
    for j, name in enumerate(names):
        try:
            rows = incoming[incoming.ticker == name]
            idx = np.searchsorted(old_days, rows.date.dt.strftime("%Y-%m-%d").to_numpy())
            valid_idx = idx < old_count
            rows, idx = rows.iloc[np.flatnonzero(valid_idx)], idx[valid_idx]
            exact = old_days[idx] == rows.date.dt.strftime("%Y-%m-%d").to_numpy()
            a, b = np.asarray(arrays["close"][idx[exact],j]), rows.close.to_numpy(float)[exact]
            good = np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
            error = np.abs(b[good]/a[good]-1)
            ok = len(error)>=10 and float(error.max())<=1e-4
            audit[name] = {"overlap":len(error),"max_relative_difference":float(error.max()) if len(error) else None,"admitted":ok}
            admitted.append(ok)
        except (KeyError, ValueError):
            admitted.append(False)
            audit[name] = {"admitted":False,"reason":"no_qualifying_overlap"}
    admitted = np.asarray(admitted,bool)
    # Reuse archived OHLCV as trailing support; only new dates use downloaded values.
    raw_folder = ROOT / "artifacts/research/worldline_final_build_2026-11-17_v1/refresh"
    previous = [pd.read_parquet(p) for p in sorted(raw_folder.glob("batch_*.parquet"))]
    if not previous:
        raise ValueError("Archived OHLCV support unavailable")
    past = pd.concat(previous,ignore_index=True)
    past.date = pd.to_datetime(past.date).dt.tz_localize(None)
    tail = incoming[incoming.date > pd.Timestamp(str(old_days[-1]))]
    raw = pd.concat([past[past.date <= pd.Timestamp(str(old_days[-1]))],tail],ignore_index=True)
    raw = raw.drop_duplicates(["date","ticker"],keep="first")
    raw = raw.set_index(["date","ticker"])
    # Verify the market proxy basis against the same archived quote observations.
    for name in DRIVERS:
        a = past[past.ticker==name][["date","close"]]
        b = incoming[incoming.ticker==name][["date","close"]]
        paired = a.merge(b,on="date",suffixes=("_a","_b"))
        x,y = paired.close_a.to_numpy(float),paired.close_b.to_numpy(float)
        good = np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0)
        if good.sum()<10 or np.max(np.abs(y[good]/x[good]-1))>1e-4:
            raise ValueError(f"Market-driver basis continuity failed: {name}")
    def value(day,name,key):
        try:return float(raw.loc[(pd.Timestamp(day),name),key])
        except (KeyError, TypeError, ValueError):return np.nan
    new_stock = np.full((len(new_days),n,13),np.nan,np.float32)
    new_close = np.full((len(new_days),n),np.nan)
    new_log = np.full((len(new_days),3),np.nan,np.float32)
    new_context = np.full((len(new_days),40),np.nan,np.float32)
    new_counts = np.zeros((len(new_days),n),np.uint16)
    new_unsafe = np.zeros((len(new_days),n),bool)
    old_r = np.asarray(arrays["stock"][...,0],float)
    r_history = np.r_[old_r,np.full((len(new_days),n),np.nan)]
    simple_f = np.r_[np.asarray(arrays["context"][:,:3],float),np.full((len(new_days),3),np.nan)]
    volume_allowed = np.isfinite(arrays["stock"][-252:,:,9]).any(0)
    for offset, day in enumerate(new_days):
        t = old_count+offset
        level = np.asarray([value(day,name,"close") for name in DRIVERS])
        before = np.asarray([value(str(grid[t-1].date()),name,"close") for name in DRIVERS])
        if not (np.isfinite(level).all() and np.isfinite(before).all() and (level>0).all() and (before>0).all()):
            raise ValueError(f"Completed market driver observations unavailable for {day}")
        ratio = level/before
        simple_f[t] = [ratio[0]-1,ratio[1]-1,ratio[2]-ratio[3]]
        new_log[offset] = [np.log(ratio[0]),np.log(ratio[1]),np.log(ratio[2])-np.log(ratio[3])]
        close = np.asarray([value(day,name,"close") for name in names])
        close[~admitted] = np.nan
        prior_close = np.asarray(arrays["close"][-1]) if offset==0 else new_close[offset-1]
        split = np.asarray([value(day,name,"stock_splits") for name in names])
        split = np.where(np.isfinite(split)&(split>0),split,1)
        good = np.isfinite(close)&np.isfinite(prior_close)&(close>0)&(prior_close>0)
        r_history[t] = np.where(good,close/prior_close-1,np.nan)
        move = np.log(np.where(good,close/prior_close,1))
        unsafe = (split!=1)&(np.abs(move)>.2)&(np.minimum(abs(move-np.log(split)),abs(move+np.log(split)))<.08)
        r_history[t,unsafe] = np.nan
        new_unsafe[offset] = unsafe
        new_close[offset] = close
        first = max(0,t-299)
        window = grid[first:t+1]
        price = {}
        for key in ("open","high","low","volume","stock_splits"):
            pivot = raw.reset_index().pivot(index="date",columns="ticker",values=key).reindex(index=window,columns=names)
            price["splits" if key=="stock_splits" else key] = pivot.to_numpy(float)
        price["splits"] = np.where(np.isfinite(price["splits"])&(price["splits"]>0),price["splits"],1)
        price["close"] = np.r_[np.asarray(arrays["close"])[first:],new_close[:offset+1]][:len(window)]
        s,c,_,count,_ = physical_view(price,simple_f[first:t+1],[np.arange(len(window))],
                                     volume_allowed,capital_returns=r_history[first:t+1])
        new_stock[offset,:,:12],new_context[offset,:6],new_counts[offset] = s[-1],c[-1],count[-1]
        new_stock[offset,~admitted] = np.nan
        new_stock[offset,unsafe,11] = np.nan
    # Refuse to advance the shared issue date on a nearly empty company panel.
    eligible_parent = np.isfinite(arrays["close"][-1])
    fresh = np.isfinite(new_close[-1]) & admitted
    if fresh.sum() < .9*eligible_parent.sum():
        raise ValueError(f"New endpoint incomplete: {fresh.sum()}/{eligible_parent.sum()} companies; retain admitted dated snapshot")
    for index,slot in (("VIX",6),("VIX3M",7)):
        try:
            primary = primary_vix(index,grid,folder)
            old_level = np.exp(np.asarray(arrays["context"][:,6],float))
            if index=="VIX3M":old_level = np.exp(np.asarray(arrays["context"][:,6:8],float).sum(1))
            good = np.isfinite(old_level)&np.isfinite(primary[:old_count])&(primary[:old_count]>0)
            if good.sum()<10 or np.max(np.abs(old_level[good]/primary[:old_count][good]-1))>.01:
                continue
            if index=="VIX":new_context[:,6] = np.log(primary[old_count:])
            else:new_context[:,7] = np.log(primary[old_count:])-new_context[:,6]
        except Exception:
            pass  # Unverified primary features remain masked, never invented.
    all_log = np.r_[np.asarray(arrays["log_drivers"]),new_log]
    with np.errstate(invalid="ignore",divide="ignore"):
        log_r = np.where(r_history>-1,np.log1p(r_history),np.nan)
    segment = np.r_[np.asarray(meta["segment"]),np.repeat(meta["segment"][-1],len(new_days))]
    parts = [np.flatnonzero(segment==i) for i in np.unique(segment)]
    total,factor_rms = ewma(log_r,parts),ewma(all_log,parts,initial=.01)
    # The causal risk kernel must replay its original prefix within float32 tolerance.
    np.testing.assert_allclose(total[:old_count].astype(np.float32),arrays["sigma_daily"],rtol=2e-6,atol=2e-8,equal_nan=True)
    beta,count = _loadings(log_r[-(252+len(new_days)):],all_log[-(252+len(new_days)):])
    new_prior = np.full((len(new_days),n,13),np.nan,np.float32)
    for i in range(len(new_days)):
        t = old_count+i
        r20,r60 = log_r[t-19:t+1],log_r[t-59:t+1]
        def rms(x,minimum):
            valid = np.isfinite(x)
            count = valid.sum(0)
            mean = np.where(valid,x*x,0).sum(0)/np.maximum(count,1)
            return np.where(count>=minimum,np.sqrt(mean),np.nan)
        new_prior[i] = np.stack([np.log(np.maximum(total[t],.0001)),np.log(np.maximum(beta[252+i,:,3],.0001)),
             *[beta[252+i,:,j] for j in range(3)],
             *[np.repeat(np.log(max(factor_rms[t,j],.0001)),n) for j in range(3)],new_stock[i,:,8],
             np.log(np.maximum(rms(r20,16),.0001)),np.log(np.maximum(rms(r60,48),.0001)),
             new_stock[i,:,3],count[252+i]/252],axis=-1)
    elapsed = (grid[old_count:].to_numpy(dtype="datetime64[D]")-np.datetime64(old_days[-1])).astype(int)
    tail_age = {}
    for key in ("facts_publication_age","facts_period_age"):
        last = np.asarray(arrays[key][-1],int)
        tail_age[key] = np.where(last[None]<9999,np.minimum(last[None]+elapsed[:,None,None],9999),9999).astype(np.uint16)
    facts = np.repeat(np.asarray(arrays["facts"][-1])[None],len(new_days),axis=0)
    limits = np.array([460]*12);limits[[5,7]] = 150
    facts[tail_age["facts_publication_age"] > limits[None,None,:]] = np.nan
    tails = {"stock":new_stock,"context":new_context,"close":new_close,"log_drivers":new_log,
             "loading_counts":new_counts,"unsafe_transition":new_unsafe,"facts":facts,
             **tail_age,"filing_memory":np.full((len(new_days),n,4),-1,np.int16),
             "prior":new_prior,"sigma_daily":total[old_count:].astype(np.float32),
             "factor_rms":factor_rms[old_count:].astype(np.float32)}
    dest = folder / "inputs"
    dest.mkdir(exist_ok=True)
    hashes = {}
    for key,relative in meta["arrays"].items():
        combined = np.concatenate([arrays[key],tails[key]],axis=0)
        np.testing.assert_array_equal(combined[:old_count],arrays[key])
        np.save(dest/relative,combined,allow_pickle=False)
        hashes[relative] = digest(dest/relative)
    save(folder/"qualification.json", {"checked_at":datetime.now(UTC).isoformat(),"target":target,
         "parent_source":meta["source_version"],"new_sessions":new_days,"fresh_endpoints":int(fresh.sum()),
         "basis_overlap":audit,"parent_prefix_preserved":True,"fit_inputs_changed":False,
         "trained_weights_changed":False,"fundamentals":"dated values carried with original ages and staleness limits",
         "source":"free Yahoo daily quotes and qualified Cboe index levels; no paid request",
         "uses_training_targets":False,"files":hashes})
    identity = "serving_"+target+"_"+digest(folder/"qualification.json")[:12]
    extended = dict(meta,sessions=dates.tolist(),segment=segment.tolist(),source_version=identity,
                    source_manifest_sha256=digest(folder/"qualification.json"))
    save(dest/"source.json",extended)
    return dest


def main():
    source = base_input()
    meta = json.loads((source/"source.json").read_text())
    target = latest_issue_session()
    if target <= meta["sessions"][-1]:
        save(RUNTIME/"refresh_result.json", {"status":"current","source":str(source),"as_of":meta["sessions"][-1],"target":target})
        return
    folder = RUNTIME / "refreshes" / target
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"inputs/source.json").exists():
        dest = folder/"inputs"
    else:
        incoming = download(meta,target,folder)
        save(RUNTIME/"refresh_progress.json", {"stage":"qualification","progress":65,"message":"Checking price basis and rebuilding trailing inputs"})
        dest = build_snapshot(source,meta,incoming,target,folder)
    if dest:
        admitted = {"source":str(dest),"as_of":target,"qualification":str(folder/"qualification.json")}
        save(RUNTIME/"latest_admitted.json",admitted)
        save(RUNTIME/"refresh_result.json", {"status":"refreshed",**admitted,"target":target,
             "checked_at":datetime.now(UTC).isoformat()})


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        admitted = json.loads((RUNTIME/"latest_admitted.json").read_text()) if (RUNTIME/"latest_admitted.json").exists() else {
            "source":str(base_input()),"as_of":json.loads((base_input()/"source.json").read_text())["sessions"][-1]}
        save(RUNTIME/"refresh_result.json", {"status":"fallback",**admitted,"target":latest_issue_session(),
             "reason":str(exc),"checked_at":datetime.now(UTC).isoformat()})
        raise
