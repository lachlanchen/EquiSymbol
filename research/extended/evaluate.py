"""Final raw-continuation comparisons on the separately reserved 512 stories."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from radial.reading import Reader
from radial.story import StoryLM, generate
from radial.story_common import CommonExitLM
from research.chat_assets import CHECKPOINT, WEIGHTS, checksum
from research.extended.data import OUT, ROOT
from research.story.data import BOUNDARY, Codec, key
from research.story.evaluate import PROMPTS, measure, qwen_sample, reverse_halves
from research.story.train import write
from research.sweep import wikipedia


def compare(records, sizes):
    sizes = np.asarray(sizes)
    rng = np.random.default_rng(20261210)
    draws = rng.integers(len(sizes), size=(10000,len(sizes)))
    bits = {a: np.array([row["bits"] for row in rows]) for a,rows in records.items()}
    paired = {}
    for ctrl in ("flat","qwen"):
        d = bits["radial"] - bits[ctrl]
        ci = np.quantile(d[draws].sum(1) / sizes[draws].sum(1), [.025,.975]).tolist()
        paired[ctrl] = {"delta": float(d.sum()/sizes.sum()), "ci": ci, "within_margin": ci[1] <= .05}
    return {"bytes":int(sizes.sum()), "bits_per_byte":{a:float(v.sum()/sizes.sum()) for a,v in bits.items()}, "paired":paired}


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    assert torch.cuda.device_count()==1 and checksum(CHECKPOINT/"model.safetensors")==WEIGHTS
    corpus = json.loads((OUT/"corpus.json").read_text())
    fit = json.loads((OUT/"fit.json").read_text())
    stories = [r["text"] for r in json.loads((ROOT/"test.json").read_text())]
    assert [key(t) for t in stories] == corpus["panels"]["test"]
    wiki = []
    for _,_,text in wikipedia(Path(".local/wiki"))["valid"]:
        raw = text.encode()
        if len(raw)>=512:
            v=raw[:512].decode(errors="ignore")
            if v not in wiki:
                wiki.append(v)
        if len(wiki)==64:
            break
    texts = stories+[reverse_halves(s) for s in stories]+wiki
    sizes = [len(s.encode()) for s in texts]
    rows = {}
    samples = {}
    for arm in ("radial","flat","qwen"):
        if arm=="qwen":
            reader=Reader(device="cuda")
            tok=reader.tokenizer
            rows[arm]=measure(reader.net,lambda s:tok.encode(s,add_special_tokens=False),tok.decode,
                        tok.convert_tokens_to_ids("<|endoftext|>"),texts,True)
            generated=[qwen_sample(reader,p) for p in PROMPTS]
            del reader
        else:
            path=ROOT/("final-"+arm)
            for f,pin in fit["releases"][arm]["files"].items():
                assert checksum(path/f)==pin
            cfg=json.loads((path/"codec.json").read_text())
            codec=Codec(cfg["words"])
            model=CommonExitLM(cfg["layout"]) if arm=="radial" else StoryLM(cfg["layout"],"flat")
            model.load_state_dict(load_file(str(path/"story.safetensors")))
            model=model.cuda().eval()
            rows[arm]=measure(model,codec.encode,codec.decode,BOUNDARY,texts)
            generated=[generate(model,codec,p,23,100,.8) for p in PROMPTS]
            del model
        samples[arm]=[dict(prompt=p,**s) for p,s in zip(PROMPTS,generated)]
        torch.cuda.empty_cache()
    n=len(stories)
    write(OUT/"test.json",dict(fit=checksum(OUT/"fit.json"),qwen_weights=WEIGHTS,
          ids=[hashlib.sha256(s.encode()).hexdigest() for s in texts],bytes=sizes,
          n_stories=n,n_wiki=len(wiki),arms=rows,samples=samples))
    summarize_archive()


def summarize_archive():
    record=json.loads((OUT/"test.json").read_text())
    assert record["fit"]==checksum(OUT/"fit.json")
    assert record["qwen_weights"]==WEIGHTS
    rows,sizes=record["arms"],record["bytes"]
    n,w=record["n_stories"],record["n_wiki"]
    assert all(len(r)==len(sizes)==len(record["ids"])==2*n+w for r in rows.values())
    order={}
    for a,v in rows.items():
        margin=[v[n+i]["bits"]-v[i]["bits"] for i in range(n)]
        order[a]=dict(correct=int(sum(d>0 for d in margin)),ties=int(sum(d==0 for d in margin)),total=n)
    write(OUT/"result.json",dict(test_sha256=checksum(OUT/"test.json"),order=order,
          stories=compare({a:r[:n] for a,r in rows.items()},sizes[:n]),
          wiki=compare({a:r[2*n:] for a,r in rows.items()},sizes[2*n:])))
    print((OUT/"result.json").read_text(),flush=True)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--summarize",action="store_true",help="Reduce the saved per-document measurements on CPU")
    if cli.parse_args().summarize:
        summarize_archive()
    else:
        main()
