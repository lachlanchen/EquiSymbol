"""Score identical UTF-8 stories under two scratch models and unadapted Qwen."""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from radial.reading import Reader
from radial.story import StoryLM, generate
from research.story.data import ROOT,OUT,BOUNDARY,Codec,key
from research.story.train import write
from research.sweep import wikipedia
from research.chat_assets import CHECKPOINT,WEIGHTS,checksum

PROMPTS = ["The little fox found a key under the snow",
           "Mia opened her umbrella. Inside it was",
           "When the old clock stopped, Pip heard",
           "On the moon, a small mouse planted a seed."]


def reverse_halves(text):
    matches=[i for i,c in enumerate(text) if c.isspace()]
    if not matches:
        return text
    cut=min(matches,key=lambda i:abs(i-len(text)/2))
    return text[cut+1:]+text[cut]+text[:cut]


@torch.inference_mode()
def measure(model, encode, decode, start_id, texts, qwen=False):
    sums=np.zeros(len(texts))
    counts=[]
    windows=[]
    for i,text in enumerate(texts):
        tokens=encode(text)
        if decode(tokens)!=text:
            raise ValueError("Text does not round trip")
        counts.append(len(tokens))
        seq=[start_id,*tokens]
        for j in range(0,len(tokens),128):
            left=max(0,j-128)
            right=min(j+128,len(tokens))
            windows.append((i,seq[left:right+1],j-left))
    for begin in range(0,len(windows),8):
        rows=windows[begin:begin+8]
        batch=torch.full((len(rows),max(len(v) for _,v,_ in rows)),start_id,dtype=torch.long,device="cuda")
        for j,(_,values,_) in enumerate(rows):
            batch[j,:len(values)]=torch.tensor(values,device="cuda")
        x,y=batch[:,:-1],batch[:,1:]
        if qwen:
            h=model.model(x,use_cache=False).last_hidden_state
            loss=torch.empty_like(y,dtype=torch.float32)
            for j in range(len(rows)):
                loss[j]=F.cross_entropy(model.lm_head(h[j]).float(),y[j],reduction="none")
        else:
            loss=model.losses(x,y)
        for j,(i,values,skip) in enumerate(rows):
            sums[i]+=float(loss[j,skip:len(values)-1].double().sum())
    return [dict(bits=v/math.log(2),tokens=n) for v,n in zip(sums,counts)]


@torch.inference_mode()
def qwen_sample(net,prompt):
    tok=net.tokenizer
    ids=torch.tensor([[tok.convert_tokens_to_ids("<|endoftext|>"),*tok.encode(prompt,add_special_tokens=False)]],device="cuda")
    state=None
    output=[]
    rng=torch.Generator(device="cuda").manual_seed(23)
    for _ in range(100):
        r=net.net.model(ids,past_key_values=state,use_cache=True)
        state=r.past_key_values
        logits=net.net.lm_head(r.last_hidden_state[0,-1]).float()
        v,t=logits.topk(40)
        token=int(t[torch.multinomial((v/.8).softmax(0),1,generator=rng)])
        if token in net.stops or token==tok.convert_tokens_to_ids("<|endoftext|>"):
            break
        output.append(token)
        ids=torch.tensor([[token]],device="cuda")
    return dict(text=tok.decode(output),ids=output,stop="limit" if len(output)==100 else "eos")


def main():
    torch.set_num_threads(2)
    assert torch.cuda.device_count()==1 and checksum(CHECKPOINT/"model.safetensors")==WEIGHTS
    fit=json.loads((OUT/"fit.json").read_text())
    corpus=json.loads((OUT/"corpus.json").read_text())
    rows=json.loads((ROOT/"test.json").read_text())
    assert [key(r["text"]) for r in rows]==corpus["panels"]["test"]
    stories=[r["text"] for r in rows]
    wiki=[]
    for _,_,text in wikipedia(Path(".local/wiki"))["valid"]:
        blob=text.encode()
        if len(blob)>=512:
            wiki.append(blob[:512].decode(errors="ignore"))
        if len(wiki)==64:break
    texts=[*stories,*map(reverse_halves,stories),*wiki]
    result=dict(protocol=checksum(Path("research/story-protocol.md")),base_sha=WEIGHTS,fit=checksum(OUT/"fit.json"),
                ids=[hashlib.sha256(x.encode()).hexdigest() for x in texts],bytes=[len(x.encode()) for x in texts],
                n_stories=len(stories),n_wiki=len(wiki),arms={},samples={})
    for arm in ("radial","flat","qwen"):
        if arm=="qwen":
            net=Reader(device="cuda")
            tok=net.tokenizer
            scored=measure(net.net,lambda s:tok.encode(s,add_special_tokens=False),tok.decode,
                           tok.convert_tokens_to_ids("<|endoftext|>"),texts,True)
            samples=[qwen_sample(net,p) for p in PROMPTS]
            del net
        else:
            path=ROOT/("final-"+arm)
            for f,pin in fit["releases"][arm]["files"].items():
                assert checksum(path/f)==pin
            c=json.loads((path/"codec.json").read_text())
            codec=Codec(c["words"]); model=StoryLM(c["layout"],arm)
            model.load_state_dict(load_file(str(path/"story.safetensors")))
            model=model.cuda().eval()
            scored=measure(model,codec.encode,codec.decode,BOUNDARY,texts)
            samples=[generate(model,codec,p,23,100,.8) for p in PROMPTS]
            del model
        result["arms"][arm]=scored
        result["samples"][arm]=[dict(prompt=p,**s) for p,s in zip(PROMPTS,samples)]
        torch.cuda.empty_cache()
    write(OUT/"test.json",result)
    n=len(stories)
    def summarize(lo,hi):
        sizes=np.array(result["bytes"][lo:hi])
        bits={a:np.asarray([r["bits"] for r in v[lo:hi]]) for a,v in result["arms"].items()}
        draws=np.random.default_rng(20261210).integers(hi-lo,size=(10000,hi-lo))
        paired={}
        for ctrl in ("flat","qwen"):
            diff=bits["radial"]-bits[ctrl]
            paired[ctrl]=dict(delta=diff.sum()/sizes.sum(),ci=np.quantile(diff[draws].sum(1)/sizes[draws].sum(1),[.025,.975]).tolist())
        return dict(bytes=int(sizes.sum()),bits_per_byte={a:v.sum()/sizes.sum() for a,v in bits.items()},paired=paired)
    metrics=dict(stories=summarize(0,n),wiki=summarize(2*n,len(texts)),order={})
    for arm,rec in result["arms"].items():
        diffs=np.array([r["bits"] for r in rec[n:2*n]])-np.array([r["bits"] for r in rec[:n]])
        metrics["order"][arm]=dict(correct=int(sum(diffs>0)),ties=int(sum(diffs==0)),total=n)
    metrics["story_qwen_noninferior"]=metrics["stories"]["paired"]["qwen"]["ci"][1]<=.05
    write(OUT/"result.json",metrics)
    print(metrics,flush=True)


if __name__=="__main__":
    main()
