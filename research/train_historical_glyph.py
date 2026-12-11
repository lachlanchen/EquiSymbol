"""Matched historical glyph decoders with the same single-card budget."""
import fcntl
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from radial.historical_glyph import GlyphHead, MODEL, symbols, tiles
from research.historical_glyph_data import PUBLIC, WORK
from research.chat_assets import checksum
from research.vision_paths import gpu_lock
from research.vision_data import atom


def main(compact=False):
    with gpu_lock().open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert torch.cuda.device_count()==1
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32=True
        roster=json.loads((PUBLIC/"reservation.json").read_bytes())
        assert checksum(PUBLIC/"rows.json")==roster["rows"] and checksum(WORK/"data.npz")==roster["data"]
        rows=json.loads((PUBLIC/"rows.json").read_bytes())
        train=np.array([r["fit"] for r in rows],bool)
        with np.load(WORK/"data.npz") as bank:
            x=torch.from_numpy(bank["inputs"][train]).cuda().float()/255
            target=torch.from_numpy(np.unpackbits(bank["targets"][train],axis=1).reshape(-1,32,32)).cuda()
        stages=torch.tensor([r["stage"] for r in rows if r["fit"]],device="cuda")
        MODEL.mkdir(exist_ok=True,parents=True)
        receipt={}
        for mode in (("compact",) if compact else ("symbols","binary")):
            torch.manual_seed(20261211)
            model=GlyphHead(mode).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.001,fused=True)
            gen=torch.Generator(device="cuda").manual_seed(2391)
            labels=symbols(target) if mode!="binary" else tiles(target).float()
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            for step in range(3000):
                ix=torch.randint(len(x),(64,),generator=gen,device="cuda")
                lr=.00025+(.0015-.00025)*(1+np.cos(np.pi*step/3000))/2
                opt.param_groups[0]["lr"]=lr
                logits=model(x[ix],stages[ix])
                loss=F.cross_entropy(logits,labels[ix]) if mode!="binary" else F.binary_cross_entropy_with_logits(logits,labels[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if (step+1)%500==0:
                    print(mode,step+1,float(loss),flush=True)
                    if time.monotonic()-start>900 or not torch.isfinite(loss):
                        raise RuntimeError("Fit resource or numeric limit")
            torch.cuda.synchronize()
            path=MODEL/(mode+".safetensors")
            save_file({k:v.contiguous().cpu() for k,v in model.state_dict().items()},str(path))
            receipt[mode]=dict(steps=step+1,examples=(step+1)*64,seconds=time.monotonic()-start,
                weights=checksum(path),parameters=sum(p.numel() for p in model.parameters()),
                peak_allocated=torch.cuda.max_memory_allocated(),final_batch_loss=float(loss))
            del model,opt,logits,loss,labels
        atom(PUBLIC/("compact-fit.json" if compact else "fit.json"),dict(arms=receipt,train_pairs=len(x),reservation=checksum(PUBLIC/"reservation.json"),
             gpu=torch.cuda.get_device_name(),protocol=checksum(__import__('pathlib').Path("research/vision-historical-glyph.md"))))
        print(receipt,flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact",action="store_true")
    main(parser.parse_args().compact)
