"""Measure the four learned residuals in rank space without expanding their product."""
from pathlib import Path
import numpy as np
from safetensors import safe_open
from research.vision_bridge_data import OUT, read
from research.public_qa_data import sha, write

def main():
    from research.public_qa_run import STOCK
    import torch
    torch.set_num_threads(1)
    w=Path("models/vision-chat/controls/vision-bridge.safetensors")
    b=Path(".local/multimodal/base/model.safetensors")
    assert sha(w)==read(OUT/"fit.json")["checkpoint"] and sha(b)==STOCK
    records={}
    with safe_open(w,framework="np") as state, safe_open(b,framework="pt") as base:
        for key in state.keys():
            if not key.endswith(".up.weight"):
                continue
            prefix=key.removesuffix(".up.weight")
            a=state.get_tensor(prefix+".down.weight").astype("float64")
            u=state.get_tensor(key).astype("float64")
            left=np.linalg.qr(u,mode="r")
            right=np.linalg.qr(a.T,mode="r")
            sv=np.linalg.svd(left@right.T,compute_uv=False)
            full=float(torch.linalg.vector_norm(base.get_tensor(prefix+".weight").double()))
            records[prefix]=dict(rank=int(np.sum(sv>sv[0]*1e-9)),singular_values=sv.tolist(),
                frobenius=float(np.linalg.norm(sv)),base_frobenius=full,
                relative_frobenius=float(np.linalg.norm(sv)/full),stable_rank=float(np.sum((sv/sv[0])**2)))
    assert len(records)==4 and all(r["rank"]==32 for r in records.values())
    write(OUT/"merger-norms.json",dict(checkpoint=sha(w),backbone=STOCK,projections=records))
    print({k:round(r["relative_frobenius"],5) for k,r in records.items()})

if __name__=="__main__":
    main()
