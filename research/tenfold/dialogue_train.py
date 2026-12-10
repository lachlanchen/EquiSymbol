"""Initialize, recover and package the preregistered tenfold MiniMind control."""
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from radial.factored_minimind import FactoredMiniMind
from research.chat_assets import checksum
from research.story.train import write
from research.tenfold.dialogue_data import HOME, OUT
from research.tenfold.evaluate import MiniMind, MINIMIND_WEIGHT

SEED=20261214
STEPS=6144


def svd(matrix,rank):
    u,s,v=torch.svd_lowrank(matrix.float(),q=rank+16,niter=3)
    root=s[:rank].sqrt()
    return u[:,:rank]*root, v[:,:rank]*root


@torch.no_grad()
def initialize(model,teacher):
    a,b=svd(teacher.model.embed_tokens.weight,128)
    model.vocab.weight.copy_(a)
    model.expand.weight.copy_(b)
    model.norm.weight.copy_(teacher.model.norm.weight)
    energy={}
    for index,(layer,src) in enumerate(zip(model.layers,teacher.model.layers,strict=True)):
        for name in ("input_layernorm","post_attention_layernorm"):
            getattr(layer,name).weight.copy_(getattr(src,name).weight)
        for name in ("q_norm","k_norm"):
            getattr(layer,name).weight.copy_(getattr(src.self_attn,name).weight)
        for name in ("q_proj","k_proj","v_proj","o_proj","up_proj","gate_proj","down_proj"):
            orig=src.mlp if name in ("up_proj","gate_proj","down_proj") else src.self_attn
            m=getattr(orig,name).weight
            pair=getattr(layer,name)
            a,b=svd(m,pair.right.out_features)
            pair.left.weight.copy_(a)
            pair.right.weight.copy_(b.T)
            energy[f"{index}.{name}"]=float(1-((m-a@b.T).square().sum()/m.square().sum()))
    return energy


def parity(initial,teacher):
    # Independent dense reconstruction as the official architecture's input.
    import copy
    reference=copy.deepcopy(teacher).float().eval()
    with torch.no_grad():
        reference.model.embed_tokens.weight.copy_(initial.vocab.weight@initial.expand.weight.T)
        for own,full in zip(initial.layers,reference.model.layers,strict=True):
            for name in ("q_proj","k_proj","v_proj","o_proj","up_proj","gate_proj","down_proj"):
                parent=full.mlp if name in ("up_proj","gate_proj","down_proj") else full.self_attn
                p=getattr(own,name)
                getattr(parent,name).weight.copy_(p.left.weight@p.right.weight)
        x=torch.tensor([[1,358,2981,9,550,83,2]],device=next(initial.parameters()).device)
        delta=float((reference(x).logits-initial(x)).abs().max())
        assert delta<.003,delta
    return delta


def save(model,folder,step):
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/"model.safetensors"
    save_file({k:v.detach().cpu().half().contiguous() for k,v in model.state_dict().items()},str(file))
    for name in ("tokenizer.json","tokenizer_config.json"):
        shutil.copyfile(Path("../minimind/model")/name,folder/name)
    shutil.copyfile(Path("../minimind/LICENSE"),folder/"LICENSE.upstream")
    (folder/"NOTICE.txt").write_text(
        "MiniMind-3 factored research checkpoint, modified by the EquiSymbol project.\n"
        "Original MiniMind code and tokenizer: https://github.com/jingyaogong/minimind, Apache-2.0.\n"
        "Original full-SFT weights: https://huggingface.co/jingyaogong/minimind-3-pytorch (edba70ec), Apache-2.0.\n"
        "Recovery data: https://huggingface.co/datasets/jingyaogong/minimind_dataset (312afb4f). "
        "The dataset card lists Apache-2.0 and CC BY-NC 2.0. The compressed release contains no publisher conversation files.\n"
    )
    files={n:checksum(folder/n) for n in ("model.safetensors","tokenizer.json","tokenizer_config.json","LICENSE.upstream","NOTICE.txt")}
    release=dict(parameters=sum(p.numel() for p in model.parameters()),files=files,step=step,
                 teacher_sha256=MINIMIND_WEIGHT)
    write(folder/"release.json",release)
    return release


def main():
    assert torch.cuda.device_count()==1
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    data=json.loads((OUT/"data.json").read_text())
    pins={str(p):checksum(p) for p in (OUT/"data.json", Path("radial/factored_minimind.py"),Path(__file__),
                                        Path("research/tenfold/minimind-protocol.md"))}
    sets={}
    for name,spec in data["sources"].items():
        t,m=HOME/(name+".u16"),HOME/(name+".mask")
        assert checksum(t)==spec["tokens_sha256"] and checksum(m)==spec["mask_sha256"]
        sets[name]=(np.memmap(t,mode="r",dtype="<u2"),np.memmap(m,mode="r",dtype="u1"))
    start=time.monotonic()
    teacher=MiniMind().net.cuda().requires_grad_(False).eval()
    model=FactoredMiniMind().cuda()
    assert sum(p.numel() for p in model.parameters())<=6391219
    energy=initialize(model,teacher)
    error=parity(model,teacher)
    before=save(model,HOME/"initial",0)
    # Start from exactly the same rounded values as the archived initialization.
    from safetensors.torch import load_file
    model.load_state_dict(load_file(str(HOME/"initial/model.safetensors")))
    init_time=time.monotonic()-start
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,betas=(.9,.95),fused=True)
    curve=[]
    seen={k:0 for k in sets}
    first=0
    elapsed=0.
    resume=HOME/"recovery.pt"
    if resume.exists():
        state=torch.load(resume,weights_only=True,map_location="cpu")
        assert state["pins"]==pins and state["initial"]==before["files"]["model.safetensors"]
        optimizer.load_state_dict(state["optimizer"])
        model.load_state_dict(state["model"])
        first,curve,seen,elapsed=[state[k] for k in ("step","curve","seen","seconds")]
        del state
    fit_start=time.monotonic()
    torch.set_float32_matmul_precision("high")
    for i in range(first,STEPS):
        name=("pretrain-zh","pretrain-en","sft-zh","sft-en")[i%4]
        seq,mask=sets[name]
        rng=np.random.default_rng(SEED+i)
        pos=rng.integers(len(seq)-192,size=8)[:,None]+np.arange(193)
        while not mask[pos[:,1:]].any():
            pos=rng.integers(len(seq)-192,size=8)[:,None]+np.arange(193)
        ids=torch.tensor(seq[pos].astype(np.int64),device="cuda")
        keep=torch.tensor(mask[pos[:,1:]].astype(bool),device="cuda")
        y=ids[:,1:][keep]
        optimizer.param_groups[0]["lr"]=.0003*min((i+1)/200,1)*(.1+.9*(1+math.cos(math.pi*max(i+1-200,0)/(STEPS-200)))/2)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            with torch.no_grad():
                target=teacher(ids[:,:-1],use_cache=False).logits[keep].float().softmax(-1)
            pred=model(ids[:,:-1])[keep].float()
            hard=F.cross_entropy(pred,y)
            soft=-(target*pred.log_softmax(-1)).sum(-1).mean()
            loss=(hard+soft)/2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        seen[name]+=y.numel()
        if (i+1)%256==0:
            torch.cuda.synchronize()
            seconds=time.monotonic()-fit_start+elapsed
            curve.append(dict(step=i+1,hard_nats=float(hard.detach()),soft_nats=float(soft.detach()),seconds=seconds))
            print("dialogue recovery",curve[-1],flush=True)
            torch.save(dict(step=i+1,curve=curve,optimizer=optimizer.state_dict(),model=model.state_dict(),
                            seconds=seconds,pins=pins,initial=before["files"]["model.safetensors"],seen=seen),resume.with_suffix(".tmp"))
            os.replace(resume.with_suffix(".tmp"),resume)
    final=save(model,HOME/"final",STEPS)
    write(OUT/"fit.json",dict(initial=before,final=final,teacher_parameters=sum(v.numel() for v in teacher.parameters()),
          seconds=time.monotonic()-fit_start+elapsed,initialization_seconds=init_time,peak_bytes=torch.cuda.max_memory_allocated(),
          scheduled_positions=STEPS*8*192,supervised_positions=seen,curve=curve,retained_matrix_energy=energy,
          dense_reconstruction_max_logit_error=error,pins=pins))


if __name__=="__main__":
    main()
