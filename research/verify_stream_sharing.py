"""Independently checksum and recount the parameter budget comparison from per-token losses."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from radial.stream_codec import V,LIMIT
from radial.stream_language import LanguageConfig,StreamLM
from research.stream_legend import EVIDENCE,ROOT,sha,read,write

D=ROOT/"documents/minimind"
HERE=EVIDENCE/"sharing"


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def stats(a,rows,draws,cutoff):
    n=np.bincount(rows)
    s=np.bincount(rows,weights=a)
    vals=s[draws].sum(1)/n[draws].sum(1)
    return dict(nats=float(a.mean()),ci95=np.quantile(vals,[.025,.975]).tolist(),
                head=float(a[~cutoff].mean()),tail=float(a[cutoff].mean()))


@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    run=read(HERE/"result.json")
    assert all(sha(p)==d for p,d in run["pins"].items())
    assert all(sha(D/p)==d for p,d in read(EVIDENCE/"documents/minimind.json")["files"].items())
    seq=np.memmap(D/"fit.u16",dtype="<u2",mode="r")
    freq=np.zeros(V,np.int64)
    for start in range(0,len(seq),500000):
        freq+=np.bincount(seq[start:start+500000],minlength=V)
    assert digest(freq)==run["frequency_sha"]
    ranking=list(range(LIMIT,V))+sorted(range(LIMIT),key=lambda i:(-freq[i],i))
    infrequent=np.ones(V,bool)
    infrequent[ranking[:4096]]=False
    T=run["context"]
    assert run["steps"]==4096 and run["batch"]==32 and T==256
    assert len(run["results"])==8
    for seed in run["seeds"]:
        starts=np.random.default_rng(seed+727).permutation((len(seq)-1)//T)[:4096*32]*T
        assert digest(starts)==run["orders"][str(seed)] and len(np.unique(starts))==len(starts)
    evidence={}
    replay=0
    deviation=0.
    comparisons=[("tail","shared"),("random","shared"),("tail","random"),("loop","shared")]
    for k,split in enumerate(("dev","test")):
        values=np.fromfile(D/(split+".u16"),dtype="<u2").astype(np.int64)
        index=np.fromfile(D/(split+".idx"),dtype=[("offset","<u8"),("key","S16"),("n","<u4")])
        n=(len(values)-1)//T*T
        labels=values[1:n+1]
        cutoff=infrequent[labels]
        assert np.array_equal(index["offset"],np.cumsum(index["n"])-index["n"])
        rows=np.repeat(np.arange(len(index)),index["n"])[1:n+1]
        draws=np.random.default_rng(31266+k).integers(rows[-1]+1,size=(10000,rows[-1]+1),dtype=np.int32)
        losses={}
        for rec in run["results"]:
            arm,seed=rec["arm"],rec["seed"]
            path=ROOT/"sharing"/(arm+"-"+str(seed))
            result=rec[split]
            file=path/(split+".npy")
            assert sha(file)==result["ledger"] and sha(path/"model.safetensors")==rec["weights"]
            loss,correct,tail=np.load(file)
            assert np.all(np.isfinite(loss)) and np.all(np.isin(correct,[0.,1.]))
            assert np.array_equal(cutoff,tail) and len(loss)==result["n"]==n
            assert np.count_nonzero(correct)==result["hit"] and cutoff.sum()==result["tail"]
            loss=loss.astype(np.float64)
            assert abs(loss.mean()-result["nll"])<1.e-12
            for j in range(2):
                assert abs(loss[cutoff==j].mean()-result["strata"][j])<1.e-12
            losses[arm,seed]=loss
            model=StreamLM(LanguageConfig(**rec["configuration"]))
            model.load_state_dict(load_file(str(path/"model.safetensors")))
            model.eval()
            total=sum(p.numel() for p in model.parameters())
            assert total==rec["parameters"]["total"]
            if arm=="tail":
                assert np.array_equal(model.dic.unpack.numpy().argsort(),ranking)
            # Fresh CPU restore at the first, middle and last complete block.
            pos=np.array([0,(n//T)//2,n//T-1])[:,None]*T+np.arange(T)
            logits=model(torch.from_numpy(values[pos])).double()
            y=torch.tensor(labels[pos])
            discrepancy=torch.logsumexp(logits,-1)-logits.gather(-1,y[...,None]).squeeze(-1)
            drift=float((discrepancy-torch.from_numpy(loss[pos])).abs().max())
            assert drift<.001
            deviation=max(deviation,drift)
            replay+=y.numel()
        tab={}
        for lhs,rhs in comparisons:
            tab[lhs+"-"+rhs]={str(s):stats(losses[lhs,s]-losses[rhs,s],rows,draws,cutoff) for s in run["seeds"]}
        evidence[split]=dict(tokens=n,documents=int(rows[-1]+1),differences=tab)
    choice=read(HERE/"selection.json")
    assert sha(HERE/"selection.json")==run["selection"]
    eligible=[]
    for name,x in choice["dev"].items():
        subset=[r for r in run["results"] if r["arm"]==name]
        assert len(subset)==2 and all(r["parameters"]["total"]==x["params"] for r in subset)
        delta=[r["dev"]["nll"]-next(y["dev"]["nll"] for y in run["results"] if y["arm"]=="shared"
                and y["seed"]==r["seed"]) for r in subset]
        assert sorted(delta)==sorted(x["delta"]) and x["qualifies"]==(max(delta)<=.03)
        if x["qualifies"]:
            eligible.append((x["params"],name))
    assert choice["selected"]==min(eligible)[1]
    report=dict(selection=choice["selected"],implementation=sha(Path(__file__)),
                result=sha(HERE/"result.json"),replayed=replay,max_nats_drift=deviation,
                bootstrap_unit="source document of predicted token",draws=10000,**evidence)
    write(HERE/"verified.json",report)
    print("verified",report["selection"],replay,deviation,sha(HERE/"verified.json"))


if __name__=="__main__":
    verify()
