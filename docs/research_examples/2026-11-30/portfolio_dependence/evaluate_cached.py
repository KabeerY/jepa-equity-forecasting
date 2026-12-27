"""I/O-only execution adapter for the frozen evaluator.

NumPy's NpzFile normally decompresses a requested member on *every* lookup.
The sealed evaluator repeatedly requests identical read-only scenario members.
Memoize those reads per open archive without altering any scientific function.
"""
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'code'))
from research.portfolio_dependence.run import evaluate,read,save,sha,CONFIG,location,utc

cfg=read(CONFIG);out=location(cfg)
path=next((out/'cache/audit').glob('*/forecast.npz'))
sample=np.load(path)
cls=type(sample);original=cls.__getitem__
expected={key:sample[key] for key in sample.files}
sample.close()

def cached(self,key):
    cache=getattr(self,'_worldline_read_cache',None)
    if cache is None:cache={};self._worldline_read_cache=cache
    if key not in cache:
        value=original(self,key)
        if isinstance(value,np.ndarray):value.setflags(write=False)
        cache[key]=value
    return cache[key]

cls.__getitem__=cached
with np.load(path) as f:
    for key,value in expected.items():
        np.testing.assert_array_equal(f[key],value)
        assert f[key] is f[key]

frozen=read(out/'DESIGN_FREEZE.json')
for file,digest in frozen['files'].items():assert sha(ROOT/file)==digest,file
save(out/'EVALUATION_RUNTIME_ADAPTER.json',{
    'at':utc(),'adapter_sha256':sha(__file__),'frozen_evaluator_sha256':sha(ROOT/'code/research/portfolio_dependence/run.py'),
    'operation':'memoize read-only NpzFile members per opened file; no numeric, sample, model, score, bootstrap or decision changes',
    'array_equality_members_checked':len(expected),'sample_forecast_sha256':sha(path),
    'reason':'original secondary loop repeatedly decompressed whole scenario arrays; stopped before any final score table was written',
    'primary_gate_check_retained':'primary_gate_check.json uses the original frozen functions without this adapter',
    'original_partial_log':'/tmp/worldline_portfolio_evaluation_v3.log'})
started=time.time()
evaluate(cfg)
save(out/'evaluation_runtime.json',{'at':utc(),'seconds':time.time()-started,'read_cache':True})
