"""Re-evaluate released checkpoints on source-identical text and swapped story facts."""
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from radial.story_runtime import load
from research.chat_assets import CHECKPOINT, WEIGHTS, checksum
from research.extended.data import ROOT, OUT
from research.extended.external_assets import BASE, SPECS
from research.extended.probes import cases, digest
from research.story.data import BOUNDARY
from research.story.evaluate import measure
from research.story.train import write
from research.sweep import wikipedia


class External:
    def __init__(self, folder):
        self.tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        self.net=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,dtype=torch.bfloat16).cuda().eval()
        self.eos=self.tokenizer.eos_token_id
        self.bos=self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        assert isinstance(self.bos,int)
    def encode(self,text):
        return self.tokenizer.encode(text,add_special_tokens=False)
    def decode(self,ids):
        return self.tokenizer.decode(ids,clean_up_tokenization_spaces=False)
    def losses(self,x,y):
        h=self.net.base_model(x,use_cache=False).last_hidden_state
        head=self.net.get_output_embeddings()
        return torch.stack([F.cross_entropy(head(a).float(),b,reduction="none") for a,b in zip(h,y)])
    def next_logp(self,x):
        h=self.net.base_model(x,use_cache=False).last_hidden_state[:,-1,:]
        return self.net.get_output_embeddings()(h).float().log_softmax(-1)


def fact(model,encode,decode,bos,eos,item):
    rows=[]
    for j,prompt in enumerate(item["contexts"]):
        prefix=[bos,*encode(prompt)]
        matrix=[]
        for candidate in item["answers"]:
            all_ids=[bos,*encode(prompt+" "+candidate+".")]
            if all_ids[:len(prefix)]!=prefix:
                raise ValueError("Candidate retokenized part of the original prefix")
            seq=torch.tensor([all_ids],device="cuda")
            bits=float(model.losses(seq[:,:-1],seq[:,1:])[0,len(prefix)-1:].double().sum())/math.log(2)
            matrix.append(bits)
        ids=[]
        complete=""
        for _ in range(12):
            inp=torch.tensor([[*prefix,*ids]],device="cuda")
            token=int(model.next_logp(inp).argmax(-1))
            if token in eos:break
            ids.append(token)
            complete=decode(ids)
            if re.search(r"[A-Za-z]+[^A-Za-z]",complete):break
        first=re.match(r"""^[\s"'“”‘’]*([A-Za-z]+)""",complete)
        word=first.group(1) if first else ""
        rows.append(dict(correct_index=j,bits=matrix,tie=matrix[0]==matrix[1],
                  choice_correct=matrix[j]<matrix[1-j],greedy_text=complete,first_word=word,
                  greedy_correct=word.lower()==item["answers"][j].lower()))
    return dict(**item,rows=rows)


def by_task(items):
    table={}
    for task in ["all",*sorted({r["task"] for r in items})]:
        rs=[r for r in items if task=="all" or r["task"]==task]
        table[task]={"pairs":len(rs),"ties":sum(v["tie"] for r in rs for v in r["rows"])}
        for mode in ("choice","greedy"):
            col=mode+"_correct"
            table[task][mode]={"individual":sum(b[col] for r in rs for b in r["rows"]),
                       "both":sum(all(b[col] for b in r["rows"]) for r in rs),
                       "first_miss":next((r["id"] for r in rs if not all(b[col] for b in r["rows"])),None)}
    return table


def compare(radial,external,texts):
    lengths=np.array([len(t.encode()) for t in texts])
    a,b=[np.array([v["bits"] for v in rows]) for rows in (radial,external)]
    d=a-b
    rng=np.random.default_rng(20261210)
    ix=rng.integers(len(texts),size=(10000,len(texts)))
    return dict(n=len(texts),external_bits_per_byte=float(b.sum()/lengths.sum()),
        radial_minus_external=float(d.sum()/lengths.sum()),
        ci=np.quantile(d[ix].sum(1)/lengths[ix].sum(1),[.025,.975]).tolist())


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    assert torch.cuda.device_count()==1
    original=json.loads((OUT/"test.json").read_text())
    stories=[r["text"] for r in json.loads((ROOT/"test.json").read_text())]
    n=len(stories)
    wiki=[]
    for _,_,text in wikipedia(Path(".local/wiki"))["valid"]:
        raw=text.encode()
        if len(raw)>=512:
            t=raw[:512].decode(errors="ignore")
            if t not in wiki:wiki.append(t)
        if len(wiki)==64:break
    import hashlib
    assert [hashlib.sha256(t.encode()).hexdigest() for t in stories+wiki]==original["ids"][:n]+original["ids"][2*n:]
    result=dict(primary_test=checksum(OUT/"test.json"),probe_sha256=digest(),checks={},facts={},parameters={})
    for arm in ("radial","flat","qwen","qwen_base","published_8m"):
        if arm in ("radial","flat"):
            model,codec=load(ROOT/("final-"+arm))
            model=model.cuda()
            encode,decode,bos,eos=codec.encode,codec.decode,BOUNDARY,{BOUNDARY}
        else:
            if arm=="qwen":
                folder=CHECKPOINT
                assert checksum(folder/"model.safetensors")==WEIGHTS
            else:
                folder=BASE/arm
                _,_,weight,pin=SPECS[arm]
                assert checksum(folder/weight)==pin
            model=External(folder)
            encode,decode,bos,eos=model.encode,model.decode,model.bos,{model.eos,model.bos}
        net=model.net if isinstance(model,External) else model
        result["parameters"][arm]=sum(p.numel() for p in net.parameters())
        del net
        if arm in SPECS:
            rows=measure(model,encode,decode,bos,stories+wiki)
            result["checks"][arm]=dict(spec=SPECS[arm],parameters=sum(p.numel() for p in model.net.parameters()),
                stories=compare(original["arms"]["radial"][:n],rows[:n],stories),
                wiki=compare(original["arms"]["radial"][2*n:],rows[n:],wiki),rows=rows)
        results=[fact(model,encode,decode,bos,eos,item) for item in cases()]
        result["facts"][arm]={"scores":by_task(results),"rows":results}
        del model
        torch.cuda.empty_cache()
        print(arm,result["facts"][arm]["scores"]["all"],flush=True)
    write(OUT/"external.json",result)


if __name__=="__main__":
    main()
