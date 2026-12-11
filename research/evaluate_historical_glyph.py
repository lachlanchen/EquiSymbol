"""Compare historical glyphs to reserve specimens, with character-level uncertainty."""
import json
from collections import defaultdict
import numpy as np
import torch
from radial.historical_glyph import MODEL, restore
from research.historical_glyph_data import WORK, PUBLIC, rank, STAGES
from research.vision_data import atom
from research.chat_assets import checksum


def overlap(a,b):
    return (a & b).sum((1,2))/np.maximum(1,(a | b).sum((1,2)))


def intervals(values):
    rng=np.random.default_rng(20261211)
    samples=np.concatenate([values[rng.integers(0,len(values),(250,len(values)))].mean(1) for _ in range(40)])
    return dict(mean=values.mean().item(),ci=np.quantile(samples,[.025,.975]).tolist())


def main():
    torch.set_num_threads(2)
    roster=json.loads((PUBLIC/"reservation.json").read_bytes())
    assert checksum(PUBLIC/"rows.json")==roster["rows"] and checksum(WORK/"data.npz")==roster["data"]
    rows=json.loads((PUBLIC/"rows.json").read_bytes())
    stage=np.array([r["stage"] for r in rows])
    head=np.array([r["head"] for r in rows])
    seen=np.array([r["fit"] for r in rows])
    bank=np.load(WORK/"data.npz")
    x=torch.from_numpy(bank["inputs"]).float()/255
    held,train=[np.unpackbits(bank[k],axis=1).reshape(-1,32,32) for k in ("held","targets")]
    scores={}
    foils={k:np.zeros(len(rows),int) for k in ("identity","stage")}
    for k in foils:
        groups=defaultdict(list)
        for i,r in enumerate(rows):
            groups[r["fit"],r["stage"] if k=="identity" else r["head"]].append(i)
        for indices in groups.values():
            assert len(indices)>1
            ordered=sorted(indices,key=lambda i:rank(rows[i]["held_id"]))
            foils[k][ordered]=np.roll(ordered,-1)
    prior=(np.stack([train[seen & (stage==n)].mean(0) for n in range(6)])>=.5).astype('uint8')
    samples={"modern":(x.numpy()>=.5).astype("uint8"),"era_mean":prior[stage],"training_specimen":train}
    for mode in ("symbols","binary","compact"):
        receipt=PUBLIC/("compact-fit.json" if mode=="compact" else "fit.json")
        assert checksum(MODEL/(mode+".safetensors"))==json.loads(receipt.read_bytes())["arms"][mode]["weights"]
        net=restore(mode)
        with torch.inference_mode():
            samples[mode]=torch.cat([net.draw(x[i:i+64],torch.tensor(stage[i:i+64])) for i in range(0,len(x),64)]).numpy()
    for label,mask in (("seen",seen),("novel",~seen)):
        indices=np.where(mask)[0]
        heads=np.unique(head[mask])
        def macro(v):
            return np.array([v[np.where(head[mask]==h)[0]].mean() for h in heads])
        records={}; vectors={}
        for method,output in samples.items():
            if label=="novel" and method=="training_specimen":
                continue
            good=overlap(output[mask],held[mask])
            vectors[method]=macro(good)
            rec=dict(iou=intervals(vectors[method]),by_stage={})
            for n,name in enumerate(STAGES):
                group=stage[mask]==n
                rec["by_stage"][name]=dict(n=int(group.sum()),iou=float(good[group].mean()))
            for k,idx in foils.items():
                difference=good-overlap(output[mask],held[idx[mask]])
                credit=(difference>0)+.5*(difference==0)
                rec[k]=dict(**intervals(macro(credit)),ties=int((difference==0).sum()),margin=macro(difference).mean())
            records[method]=rec
        deltas={a+"-"+b:intervals(vectors[a]-vectors[b]) for a,b in
                (("symbols","modern"),("symbols","binary"),("compact","symbols"),("compact","modern"),("compact","binary"))}
        scores[label]=dict(families=len(heads),pairs=len(indices),methods=records,deltas=deltas)
    good=lambda mode:scores["seen"]["deltas"][mode+"-modern"]["ci"][0]>0 and scores["seen"]["methods"][mode]["identity"]["mean"]>.5
    small=good("compact") and all(scores[g]["deltas"]["compact-symbols"]["ci"][0]>-.02 for g in scores)
    chosen="compact" if small else ("symbols" if good("symbols") else None)
    atom(PUBLIC/"evaluation.json",dict(scores=scores,selected=chosen,receipt=checksum(PUBLIC/"reservation.json")))
    print(chosen, {g:{k:round(v["iou"]["mean"],4) for k,v in t["methods"].items()} for g,t in scores.items()})


if __name__=="__main__":
    main()
