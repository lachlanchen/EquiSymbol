"""Evaluate matched control and count-only predictor on the fixed transfer cohort."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from radial.model import Model
from radial.runtime import Reader
from research.sweep import wikipedia,write
from research.transfer import go_docs,base_prob,score_sequence,summarize


def main():
    p=argparse.ArgumentParser()
    p.add_argument("flat",type=Path)
    p.add_argument("go_archive",type=Path)
    p.add_argument("wikidir",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    cfg=json.loads((args.flat/"config.json").read_text())
    released=json.loads(Path('model/config.json').read_text())
    if cfg!=released:raise ValueError("Flat config differs from the released training configuration")
    for name in ['tokenizer.json','memory1.npz','memory2.npz']:
        if (args.flat/name).read_bytes()!=Path('model',name).read_bytes():raise ValueError(name)
    flat_run=json.loads((args.flat/"evidence/gpu.json").read_text())["runs"]["flat"]
    original=json.loads(Path("evidence/gpu.json").read_text())["runs"]["flat"]
    # A replay on the identical device may differ slightly across CUDA kernel executions.
    if abs(original["test"]["nll"]-flat_run["test"]["nll"])>.01:
        raise ValueError("Flat replay test loss differs by over .01 nats/token")
    reader=Reader()
    reader.model=Model(cfg['size'],cfg['groups'],np.empty((cfg['size'],0),np.float32),
                       cfg['prior'],cfg['width'],cfg['context'],cfg['layers'],"flat",True)
    reader.model.load_state_dict(load_file(str(args.flat/"flat.safetensors")))
    reader.model.eval()
    unigram=np.array(cfg['prior'],float);unigram/=unigram.sum()
    previous=json.loads(Path("evidence/transfer.json").read_text())
    results={"radial":previous,"flat":{},"unigram":{}}
    for name,docs in (("go",go_docs(args.go_archive)),("wiki",wikipedia(args.wikidir)["test"])):
        for control in ("flat","unigram"):results[control][name]={"rows":[]}
        for idx,(path,sha,text) in enumerate(docs):
            text=text.encode()[:8192].decode(errors="ignore")
            tokens=[reader.boundary,*reader.encoder.encode(text).ids,reader.boundary]
            old=previous[name]["rows"][idx]
            assert (path,sha,len(text.encode()),len(tokens)-1)==(old["name"],old["sha256"],old["bytes"],old["positions"])
            for control,base in (("flat",base_prob(reader,tokens)),("unigram",unigram[tokens[1:]])):
                results[control][name]["rows"].append(old|{"bits":score_sequence(tokens,base)})
        for control in ("flat","unigram"):
            r=results[control][name]
            r['summary']=summarize(r['rows'])
    for regions in results.values():
        for r in regions.values():
            rows=r['rows']; sizes=np.array([x['bytes'] for x in rows])
            diffs=np.array([x['bits']['adaptive']-x['bits']['cache1'] for x in rows])
            ix=np.random.default_rng(341).integers(len(rows),size=(10000,len(rows)))
            r['summary']['adaptive_minus_cache1']={'mean':diffs.sum()/sizes.sum(),
                'ci95':np.quantile(diffs[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist()}
    write(Path('evidence/transfer-controls.json'),dict(results=results,flat_weight_sha256=hashlib.sha256((args.flat/"flat.safetensors").read_bytes()).hexdigest(),
        original_flat_nll=original['test']['nll'],replayed_flat_nll=flat_run['test']['nll']))
    print(original['test']['nll'],flat_run['test']['nll'])


if __name__=="__main__":main()
