"""Recompute ratios and cluster bootstrap intervals from native document losses."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from research.sweep import write

OUT=Path("evidence/parity")


def check(report,table,arm,ctrl):
    x=np.array(table[arm])
    y=np.array(table[ctrl])
    delta=(x[:,:,1]-y[:,:,1]).sum(0)/len(x)
    n=x[0,:,0]
    rng=np.random.Generator(np.random.PCG64(7321))
    draws=np.empty(10000)
    for i in range(0,10000,250):
        ix=rng.integers(0,len(n),(250,len(n)))
        # Frequency counts, in contrast to row indexing used by the primary estimator.
        mult=np.stack([np.bincount(row,minlength=len(n)) for row in ix])
        draws[i:i+250]=np.exp((mult@delta)/(mult@n))
    interval=np.percentile(draws,[2.5,97.5])
    ratio=math.exp(math.fsum(delta)/math.fsum(n))
    np.testing.assert_allclose(interval,report["ci"],rtol=0,atol=1e-12)
    assert abs(ratio-report["ratio"])<1e-12 and bool(interval[1]<=1.01)==report["parity"]
    return max(abs(ratio-report["ratio"]),max(abs(interval-report["ci"])))


def run():
    checks=0
    maximum=0.
    sources=[]
    for domain in ("python","wiki","wiki8192","wiki32768"):
        for split in ("external","historical"):
            root=OUT/(domain+"-"+split)
            report=json.loads(root.with_suffix(".json").read_text())
            raw=root.with_suffix(".rows.json").read_bytes()
            assert hashlib.sha256(raw).hexdigest()==report["ledger"]
            ledger=json.loads(raw)
            assert len(set(ledger["documents"]))==report["documents"]
            sources.append(report["ledger"])
            for label in ("updates","time"):
                table=ledger["conditions"][label]
                result=report["report"][label]
                for ctrl,expected in result["comparisons"].items():
                    maximum=max(maximum,check(expected,table,report["candidate"],ctrl))
                    checks+=1
                for pair,expected in result["online"].items():
                    arm,ctrl=pair.split(" vs ")
                    maximum=max(maximum,check(expected,table,arm,ctrl))
                    checks+=1
    write(OUT/"recount.json",dict(intervals=checks,max_absolute_error=maximum,documents_sha256=sources))


if __name__=="__main__":run()
