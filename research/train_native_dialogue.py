"""Continue the terminal native model on reviewed conversation threads on one GPU."""
from collections import Counter,defaultdict
import fcntl
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from radial.native_decode import generate_cached
from radial.native_glyph import NativeGlyphLM,codec
from research.native_dialogue_data import WORK,digest
from research.native_glyph_data import PUBLIC,RUN,TEXT,SEED,Sources,put,read,sha
from research.train_native_glyph import device_batch
from research.vision_paths import gpu_lock

STEPS=12000
HALT=False


class Conversations:
    def __init__(self,split):
        self.data=np.memmap(WORK/(split+".u16"),mode="r",dtype="<u2")
        self.domains=defaultdict(list)
        for row in read(WORK/(split+".json")):
            self.domains[row[3]].append(row)

    def tensors(self,rows):
        width=max(r[1]+r[2]-1 for r in rows)
        x=torch.zeros((len(rows),width),dtype=torch.long)
        y=torch.full_like(x,-100)
        for i,(offset,p,n,*_) in enumerate(rows):
            s=torch.from_numpy(self.data[offset:offset+p+n].astype(np.int64))
            x[i,:len(s)-1]=s[:-1]
            y[i,p-1:p+n-1]=s[p:]
        return x,y,None

    def held(self):
        for name,rows in self.domains.items():
            groups=defaultdict(list)
            for r in rows:
                groups[r[-1]].append(r)
            for g in sorted(groups,key=lambda k:digest("native-dialogue-held/"+k))[:64]:
                yield name,min(groups[g],key=lambda r:digest(str(r[:3])))


@torch.inference_mode()
def assess(model,tok,val,tag,device):
    model.eval()
    groups=defaultdict(list)
    samples=[]
    for domain,r in val.held():
        x,y,_=val.tensors([r])
        nll,_=model.loss(x.to(device),y.to(device))
        groups[domain].append(float(nll))
        if len(groups[domain])<=4:
            offset,p,n=r[:3]
            prefix=val.data[offset:offset+p].astype(int).tolist()
            # Exact training-format prompt IDs; public chat can reconstruct untruncated histories.
            ids=prefix[:]
            answer=[]
            for j in range(96):
                h=model.hidden(torch.tensor([ids[-512:]],device=device))[:,-1]
                leaf=int(model.distribution(h).argmax(-1))
                if leaf==2:
                    break
                answer.append(leaf)
                ids.append(leaf)
            samples.append(dict(domain=domain,group=r[-1],prompt=tok.decode(prefix,skip_special_tokens=False),
                output=tok.decode(answer,skip_special_tokens=False),stop="eos" if leaf==2 else "limit"))
    result=dict(means={k:sum(v)/len(v) for k,v in groups.items()},rows=groups,samples=samples)
    put(WORK/(tag+".json"),result)
    model.train()
    return result


@torch.inference_mode()
def terminal_text(model):
    manifest=read(TEXT/"manifest.json")
    test=np.load(TEXT/"test_tokens.npy",mmap_mode="r")
    import hashlib
    if hashlib.sha256(memoryview(test)).hexdigest()!=manifest["sha256"]["test_tokens"]:
        raise ValueError("Held corpus changed")
    bits,tokens=0.,0
    # The first token in each independent window supplies the initial context.
    for j in range(0,len(test)-1,256):
        ids=torch.from_numpy(test[j:j+257].astype(np.int64))[None].cuda()
        nll,_=model.loss(ids[:,:-1],ids[:,1:])
        n=ids.numel()-1
        bits+=float(nll)*n/math.log(2);tokens+=n
    return dict(bits_per_token=bits/tokens,tokens=tokens,sha256=manifest["sha256"]["test_tokens"])


def checkpoint(model,opt,step,parent,binding,targets):
    folder=WORK/"fit"
    folder.mkdir(parents=True,exist_ok=True)
    tmp=folder/"resume.tmp"
    torch.save(dict(step=step,model=model.state_dict(),opt=opt.state_dict(),parent=parent,
                    targets=targets,binding=binding),tmp)
    tmp.replace(folder/"resume.pt")


def run():
    exit_record=read(RUN/"exit.json")
    if not exit_record["complete"]:
        print("A partial base checkpoint has no terminal evaluation.",flush=True)
        return
    receipt=read(RUN/"checkpoint.json")
    if receipt["step"]!=exit_record["step"] or sha(RUN/"preview.safetensors")!=receipt["weights"]:
        raise ValueError("Base checkpoint closure failed")
    if (WORK/"decision.json").is_file():
        return
    source=read(PUBLIC/"dialogue-data.json")
    if any(sha(WORK/k)!=v for k,v in source["files"].items()):
        raise ValueError("Conversation data differ from enrolled sources")
    binding={str(p):sha(p) for p in (Path(__file__),PUBLIC/"dialogue-data.json",Path("radial/native_glyph.py"),
        Path("radial/block.py"),Path("research/native_glyph_data.py"),RUN/"checkpoint.json")}
    tok=codec()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED+1)
    model=NativeGlyphLM().cuda()
    model.load_state_dict(load_file(str(RUN/"preview.safetensors")),strict=True)
    train,val=Conversations("train"),Conversations("dev")
    orig=Sources(tok)
    parent=receipt["weights"]
    if not (WORK/"parent.json").exists():
        assess(model,tok,val,"parent","cuda")
    if not (WORK/"base-test.json").exists():
        put(WORK/"base-test.json",terminal_text(model))
    opt=torch.optim.AdamW(model.parameters(),lr=.00012,betas=(.9,.95),weight_decay=.05,fused=True)
    step,targets=0,0
    saved=WORK/"fit/resume.pt"
    if saved.is_file():
        obj=torch.load(saved,map_location="cpu",weights_only=True)
        if obj["binding"]!=binding or obj["parent"]!=parent:
            raise ValueError("Continuation inputs changed")
        model.load_state_dict(obj["model"])
        opt.load_state_dict(obj["opt"])
        step,targets=obj["step"],obj["targets"]
        del obj
    model.train()
    while step<STEPS and not HALT:
        step+=1
        lap,slot=divmod(step-1,10)
        if slot<6:
            domains=sorted(train.domains)
            domain=domains[(lap+slot)%len(domains)]
            pool=train.domains[domain]
            rng=np.random.default_rng(SEED+1000000+step)
            data=train.tensors([pool[i] for i in rng.integers(len(pool),size=16)])
        else:
            data,domain=orig.batch((lap+20000)*10+(3,5,8,1)[slot-6])
        x,y,pic=device_batch(*data)
        opt.param_groups[0]["lr"]=.00012*min(1.,step/200)*(.15+.85*(1+math.cos(math.pi*step/STEPS))/2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            nll,ink=model.loss(x,y,pic)
        (nll+.12*ink).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        targets+=int((y>=0).sum())
        if step%100==0:
            put(WORK/"progress.json",dict(step=step,targets=targets,domain=domain,nll=float(nll.detach())))
        if step%500==0:
            checkpoint(model,opt,step,parent,binding,targets)
    checkpoint(model,opt,step,parent,binding,targets)
    if step<STEPS:
        return
    folder=WORK/"terminal"
    folder.mkdir(parents=True,exist_ok=True)
    tmp=folder/"model.tmp"
    state={k:v.detach().cpu().to(torch.bfloat16 if v.is_floating_point() else v.dtype).contiguous() for k,v in model.state_dict().items()}
    cumulative=receipt["step"]+step
    save_file(state,str(tmp),metadata={"step":str(cumulative),"model":"EquiSymbol Native Glyph LM","initialization":"random"})
    tmp.replace(folder/"model.safetensors")
    put(folder/"release.json",dict(step=cumulative,weights=sha(folder/"model.safetensors"),parent=parent,targets=targets+receipt["targets"]))
    model.load_state_dict(state)
    candidate=assess(model,tok,val,"candidate","cuda")
    base=read(WORK/"parent.json")
    decision={k:candidate["means"][k]<base["means"][k] for k in ("crosswoz","oasst_en")}
    put(WORK/"candidate-test.json",terminal_text(model))
    put(WORK/"decision.json",dict(conditional_loss_pass=all(decision.values()),by_domain=decision,base=base["means"],
          candidate=candidate["means"],weights=sha(folder/"model.safetensors"),parent=parent,steps=step,targets=targets))


def stop(*_):
    global HALT
    HALT=True


if __name__=="__main__":
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    index=int(os.environ["EQUISYMBOL_TRAIN_GPU"])
    with gpu_lock().with_name(f"ilm_gpu{index}.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
