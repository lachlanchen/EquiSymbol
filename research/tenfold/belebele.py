"""Freeze or score aligned official English and Chinese reading questions."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import requests
import torch

from radial.factored_minimind import FactoredMiniMind
from radial.story_runtime import load
from research.chat_assets import checksum
from research.story.data import BOUNDARY
from research.story.train import write
from research.tenfold.data import OUT,WORK
from research.tenfold.dialogue_data import HOME,dialogue
from research.tenfold.evaluate import MiniMind

REV="c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
LANGUAGES={"en":"eng_Latn","zh":"zho_Hans"}
LETTERS="ABCD"
RES=OUT/"external-reservation.json"


def source(lang):
    fp=HOME/(LANGUAGES[lang]+".jsonl")
    if not fp.exists():
        r=requests.get(f"https://huggingface.co/datasets/facebook/belebele/resolve/{REV}/data/{fp.name}",timeout=45)
        r.raise_for_status();fp.write_bytes(r.content)
    rows=[json.loads(l) for l in fp.read_text().splitlines()]
    keys={(r["link"],r["question_number"]):r for r in rows}
    assert len(keys)==len(rows)==900
    return fp,keys


def reserve():
    data={l:source(l) for l in LANGUAGES}
    common=set.intersection(*(set(rows) for _,rows in data.values()))
    links=sorted({url for url,_ in common},key=lambda s:hashlib.sha256(("Belebele:"+s).encode()).digest())
    cases=[(url,min(n for l,n in common if l==url)) for url in links[:128]]
    assert len(cases)==128
    write(RES,dict(revision=REV,sources={lang:checksum(f) for lang,(f,_) in data.items()},
                   common_questions=len(common),common_passages=len(links),cases=cases,
                   protocol=checksum(Path("research/tenfold/belebele-protocol.md")),scorer=checksum(Path(__file__))))


def prompt(row,lang,k):
    opts=[row[f"mc_answer{(j+k)%4+1}"] for j in range(4)]
    tail="Reply with only the letter." if lang=="en" else "只写选项字母。"
    return row["flores_passage"]+"\n\n"+row["question"]+"\n"+"\n".join(f"{a}. {s}" for a,s in zip(LETTERS,opts))+"\n"+tail


@torch.inference_mode()
def evaluate():
    spec=json.loads(RES.read_text());assert spec["scorer"]==checksum(Path(__file__))
    selection=json.loads((OUT/"result.json").read_text())["selected"]
    assert (HOME/"final/release.json").is_file() and Path("evidence/tenfold-dialogue/result.json").is_file()
    data={}
    for lang in LANGUAGES:
        f,data[lang]=source(lang)
        assert checksum(f)==spec["sources"][lang]
    results={}
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    for arm in ("reference","micro","teacher","initial","final"):
        story=arm in ("reference","micro")
        if story:
            m,t=load(Path("docs/model") if arm=="reference" else WORK/selection)
            enc,dec,eos=t.encode,t.decode,BOUNDARY
            def next_logit(x):return m.next_logp(x)[0]
        else:
            if arm=="teacher":
                wrapper=MiniMind()
                m,t=wrapper.net,wrapper.codec
                del wrapper
                def next_logit(x):return m(x,use_cache=False,logits_to_keep=1).logits[0,-1]
            else:
                m,t=FactoredMiniMind.load(HOME/arm)
                def next_logit(x):return m(x)[0,-1]
            def enc(s):return t.encode(s,add_special_tokens=False)
            def dec(ids):return t.decode(ids,clean_up_tokenization_spaces=False)
            eos=t.eos_token_id
        m=m.cuda().eval()
        token_ids=[enc(letter) for letter in LETTERS]
        assert all(len(v)==1 and dec(v)==letter for v,letter in zip(token_ids,LETTERS))
        indices=torch.tensor([v[0] for v in token_ids],device="cuda")
        ans={}
        for lang in LANGUAGES:
            entries=[]
            for url,idx in spec["cases"]:
                r=data[lang][url,idx]
                trials=[]
                for shift in range(4):
                    user=prompt(r,lang,shift)
                    if story:
                        seq=[BOUNDARY,*enc(user+("\nAnswer:" if lang=="en" else "\n答案："))]
                    else:seq=enc(dialogue(user,t))
                    limit=256 if story else 32768
                    x=torch.tensor([seq[-limit:]],device="cuda")
                    logits=next_logit(x)
                    dist=logits[indices].float().log_softmax(-1)
                    gold=(int(r["correct_answer_num"])-1-shift)%4
                    choice=int(dist.argmax())
                    rec=dict(shift=shift,gold=LETTERS[gold],choice=LETTERS[choice],correct=choice==gold,
                             logp_given_four=dist.tolist(),input_tokens=len(seq),cropped=len(seq)>limit)
                    if shift==0:
                        ids=[]; stop="limit"; token=int(logits.argmax())
                        for newpos in range(8):
                            if token==eos:
                                stop="eos"; break
                            ids.append(token)
                            if newpos<7:
                                x=torch.tensor([(seq+ids)[-limit:]],device="cuda")
                                token=int(next_logit(x).argmax())
                        text=dec(ids)
                        label=re.match(r"^\s*([A-D])(?:\b|[.、，。:：])",text)
                        rec.update(free_text=text,stop=stop,free_label=label.group(1) if label else None,
                                   free_correct=bool(label and label.group(1)==LETTERS[gold]))
                    trials.append(rec)
                entries.append(dict(link=url,question_number=idx,rotations=trials))
            ans[lang]=entries
        results[arm]=ans
        del m
        torch.cuda.empty_cache()
        print("external reading",arm,flush=True)
    write(OUT/"external-rows.json",results)
    summary={}
    for arm,rows in results.items():
        base="reference" if arm in ("reference","micro") else "teacher"
        summary[arm]={}
        for lang,entries in rows.items():
            def rates(rs):return np.array([sum(z["correct"] for z in rec["rotations"])/4 for rec in rs])
            delta=rates(entries)-rates(results[base][lang])
            ix=np.random.default_rng(20261215).integers(len(delta),size=(10000,len(delta)))
            canonical=[r["rotations"][0] for r in entries]
            summary[arm][lang]=dict(n=len(entries),rotated_accuracy=float(rates(entries).mean()),
                all_four=int((rates(entries)==1).sum()),original=sum(r["correct"] for r in canonical),
                free=sum(r["free_correct"] for r in canonical),valid_free=sum(r["free_label"] is not None for r in canonical),
                cropped=sum(any(z["cropped"] for z in r["rotations"]) for r in entries),
                delta=float(delta.mean()),ci=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())
    write(OUT/"external.json",dict(reservation=checksum(RES),rows=checksum(OUT/"external-rows.json"),models=summary))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("reserve","score"))
    if p.parse_args().action=="reserve":reserve()
    else:evaluate()
