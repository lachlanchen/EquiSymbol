"""Recompute every aggregate and compare every conditional with the dense decoder on CPU."""
from pathlib import Path
import hashlib
import numpy as np
from safetensors.torch import load_file
import torch
from radial.symbol_budget import ARMS,BudgetLM
from research.train_symbol_budget import stream,legend,WORK,PUB,SEEDS,B,T,N
from research.native_glyph_data import read,sha,put

REFERENCE = {"native":"full","tied":"full","tier":"factor","factor":"tied",
             "factor-ink":"factor-random","tier-ink":"tier-random"}


def compare(loss, ranks):
    diff = np.asarray(loss,dtype=np.float64)
    # The first six complete 256-position blocks can depend on the shared document.
    kept=diff[:,1536:]
    q=np.pad(kept,((0,0),(0,1))).reshape(2,-1,T)
    by_block=q.mean(axis=0).sum(1)
    counts=np.full(len(by_block),T)
    counts[-1]-=1
    samples=by_block[ranks].sum(1)/counts[ranks].sum(1)
    return dict(full_per_seed=diff.mean(1).tolist(),per_seed=kept.mean(1).tolist(),
                mean=float(kept.mean()),ci95=np.quantile(samples,[.025,.975]).tolist())


def recount():
    torch.set_num_threads(1)
    data=read(PUB/"result.json")
    assert all(sha(k)==v for k,v in data["bindings"].items())
    val={k:stream(k) for k in ("dev","test")}
    order_size=(339389076-1)//T
    orders={}
    for seed in SEEDS:
        offsets=(np.random.default_rng(seed).permutation(order_size)[:N*B]*T)
        assert len(np.unique(offsets))==N*B
        orders[seed]=hashlib.sha256(offsets.tobytes()).hexdigest()
    rows,losses,dev={}, {},{}
    drift=0.
    for r in data["rows"]:
        run=WORK/r["name"]
        assert r["order"]==orders[r["seed"]]
        assert r["targets"]==N*B*T==sum(x["targets"] for x in r["steps"])
        assert sha(run/"weights.safetensors")==r["weights"]
        net=BudgetLM(r["arm"],legend()).eval()
        net.load_state_dict(load_file(str(run/"weights.safetensors")))
        assert sum(p.numel() for p in net.parameters())==r["total_params"]
        for stage,ref in (("dev",r["steps"][-1]["dev"]),("test",r["test"])):
            score=run/(stage+".npz")
            assert sha(score)==r[stage+"_scores"]
            with np.load(score) as f:
                nll,hit=f["nll"].astype(np.float64),f["exact"]
            assert len(hit)==len(nll)==ref["n"]==65535
            assert int(hit.sum())==ref["top1"] and np.isfinite(nll).all()
            assert abs(nll.mean()-ref["nats"])<1e-10
            if stage=="test":
                assert int(hit[1536:].sum())==r["no_bridge"]["top1"]
                assert abs(nll[1536:].mean()-r["no_bridge"]["nats"])<1e-10
                losses[r["arm"],r["seed"]]=nll
            else:
                dev[r["arm"],r["seed"]]=nll
            # The same fixed held block is checked against every terminal model.
            with torch.inference_mode():
                a=torch.from_numpy(np.array(val[stage][1792:1792+T+1],dtype=np.int64))[None]
                x,y=a[:,:-1],a[:,1:]
                dense=-net.log_probs(x).gather(2,y[...,None]).flatten().numpy()
                error=np.abs(nll[1792:1792+T]-dense)
                drift=max(drift,float(error.max()))
                assert error.max()<.001 and abs(float(net(x,y))-dense.mean())<1.e-5
        rows[r["arm"],r["seed"]]=r
    assert len(rows)==len(SEEDS)*len(ARMS)==18
    runs={}
    for name in ARMS:
        a,b=[rows[name,s] for s in SEEDS]
        assert a["total_params"]==b["total_params"]
        runs[name]=dict(parameters=a["total_params"],vocabulary_and_ink=a["total_params"]-a["trunk"],
             dev_nats=[float(dev[name,s].mean()) for s in SEEDS],test_nats=[float(losses[name,s].mean()) for s in SEEDS],
             no_bridge_nats=[q["no_bridge"]["nats"] for q in (a,b)],
             top1=[q["test"]["top1"]/65535 for q in (a,b)],
             peak_bytes=max(a["peak_bytes"],b["peak_bytes"]),
             targets_per_second=2*N*B*T/(a["train_seconds"]+b["train_seconds"]))
    boot=np.random.default_rng(43561).integers(0,250,(10000,250))
    pairs={}
    for name,reference in list(REFERENCE.items())+[("tier-ink","tied"),("native","tied"),("factor-ink","tied"),
                              ("tier-ink","tier"),("factor-ink","factor")]:
        small=runs[name]["parameters"]
        large=runs[reference]["parameters"]
        gap=[float((dev[name,s]-dev[reference,s]).mean()) for s in SEEDS]
        pairs[name+" vs "+reference]=dict(fraction_saved=1-small/large,dev=gap,
             smaller_near_parity=bool(small<large and max(gap)<=.03),
             test=compare([losses[name,s]-losses[reference,s] for s in SEEDS],boot))
    put(PUB/"recount.json",dict(trainer=sha(PUB/"result.json"),code=sha(Path(__file__)),seeds=list(SEEDS),
        total_targets=len(rows)*N*B*T,runs=runs,pairs=pairs,
        cpu_replay=dict(positions=2*T*len(rows),max_abs_nats=drift),
        interval="Resample 250 nonoverlapping context blocks jointly across two fixed seeds, 10,000 draws, excluding six leading shared-context blocks. Descriptive, not independent model replicates."))
    for arm,m in runs.items():
        print(arm,m["parameters"],*(round(x,5) for x in m["test_nats"]),round(m["targets_per_second"]))
    print("verified",sha(PUB/"recount.json"))


if __name__=="__main__":
    recount()
