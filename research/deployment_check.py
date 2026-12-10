"""Verify release weights and the two local systemd API listeners."""
import json
from pathlib import Path
from time import perf_counter

import requests
import torch

from radial.runtime import Reader

def request(path, **payload):
    start = perf_counter()
    response = requests.post(path,json=payload,timeout=90)
    response.raise_for_status()
    return dict(seconds=perf_counter()-start, response=response.json())

def main():
    torch.set_num_threads(1)
    result = dict(scratch={},reading=[])
    for folder,prompt in (("python-lexical","from collections import "),("wiki-lexical","The next day"),("wiki32768-lexical-time","The next day")):
        reader = Reader(Path("models",folder))
        output = reader.complete(prompt,12,341)
        mass = reader.distribution([reader.boundary,*reader.encoder.encode(prompt).ids])
        assert mass.min()>0 and abs(float(mass.double().sum())-1)<1e-5
        result["scratch"][folder] = dict(cpu=output, vocabulary=mass.numel(), mass=float(mass.double().sum()))
        if folder=="python-lexical":
            live=request("http://127.0.0.1:8178/v1/completions",prompt=prompt,max_new_tokens=12,seed=341)
            assert live["response"]==output
            result["python_http"]=live
    for route,passage,question in (("bounded-answer","茶叶放在蓝盒里，咖啡放在红盒里。","咖啡放在哪里？"),
                                    ("bounded-answer","Mina received badge KT-72. Leo received badge MB-19.","Which badge did Leo receive?"),
                                    ("passage-answer","The harbor opened in 1981.","When did the harbor open?"),
                                    ("span-answer","The harbor opened in 1981.","When did the harbor open?")):
        live=request("http://127.0.0.1:8179/v1/"+route,passage=passage,question=question)
        result["reading"].append(dict(route=route,passage=passage,question=question,**live))
    bad=requests.post("http://127.0.0.1:8179/v1/bounded-answer",json=dict(passage="",question="x"),timeout=10)
    assert bad.status_code==422
    result["invalid_status"]=bad.status_code
    out=Path("evidence/deployment-parity.json")
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(out)

if __name__=="__main__":
    main()
