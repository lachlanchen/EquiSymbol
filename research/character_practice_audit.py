"""Independently audit the trained tensors, held source split, stops and paired counts."""
import gzip
import json
from pathlib import Path
import re

import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer

from radial.vision_chat import BASE
from research.character_practice_data import LOCAL,OUT,WEIGHT
from research.character_chat_trial import SPECIALIST
from research.formation_views import FAMILY,LABELS
from research.public_qa_data import sha,write
from research.vision_bridge_data import read
from research.vision_paths import ilm_root


def audit():
    result,freeze,fit=[read(OUT/n) for n in ("result.json","freeze.json","fit.json")]
    assert result["freeze"]==sha(OUT/"freeze.json") and result["grades"]==sha(OUT/"grades.json")
    assert all(sha(OUT/n)==v for n,v in freeze["files"].items())
    assert fit["weights"]==sha(WEIGHT) and fit["parent"]==sha(SPECIALIST)
    changed=total=0
    with safe_open(SPECIALIST,framework="np") as old,safe_open(WEIGHT,framework="np") as new:
        assert old.keys()==new.keys()
        for k in old.keys():
            a,b=old.get_tensor(k),new.get_tensor(k)
            assert a.shape==b.shape and np.isfinite(b).all()
            total+=b.size
            changed+=int(np.count_nonzero(a!=b))
    assert changed>0 and total==fit["trainable"]
    roster=read(LOCAL/"roster.json")["fresh"]
    training=read(LOCAL/"train.json")
    r=read(OUT/"reservation.json")
    assert sha(LOCAL/"train.json")==r["train"] and sha(LOCAL/"roster.json")==r["roster"]
    train_heads={FAMILY(a["head"]) for a in training}
    assert len(train_heads)==768 and not train_heads.intersection(FAMILY(a["head"]) for a in roster)
    train_pixels={sha(a["path"]) for a in training}
    held_pixels={sha(a[v]) for a in roster for v in ("full","missing")}
    assert not train_pixels&held_pixels and len(held_pixels)==96
    want={a["xu_id"] for a in roster}
    with gzip.open(ilm_root()/"datasets/ilm_etym/zh/shuowen.jsonl.gz","rt") as f:
        evidence={a["id"]:a for a in map(json.loads,f) if a["id"] in want}
    assert len(evidence)==48
    grades={(a["head"],a["arm"]):a for a in read(OUT/"grades.json") if a["group"]=="fresh"}
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    stop=read(Path(BASE)/"generation_config.json")["eos_token_id"]
    stops={stop} if isinstance(stop,int) else set(stop)
    answers={}
    manual_examples={}
    for arm in ("updated","released"):
        data=read(OUT/(arm+".json"))
        for a in [*data["answers"],*data["controls"].values()]:
            assert tok.decode(a["ids"],skip_special_tokens=True)==a["text"]
            assert (a["ids"][-1] in stops)==(a["stop"]=="eos")
        answers[arm]={(a["head"],a["view"]):a for a in data["answers"] if a["group"]=="fresh"}
        assert len(answers[arm])==96
        for k in ("full","missing","both","explicit"):
            assert sum(grades[a["head"],arm][k] for a in roster)==result["totals"]["fresh"][arm][k]
    diff=[]
    for row in roster:
        head=row["head"]
        entry=evidence[row["xu_id"]]
        assert (entry["char"],entry["text"])==(head,row["quote"])
        assert row["semantic"] in entry["semantic"] and row["phonetic"] in entry["phonetic"]
        new,old=[grades[head,a]["both"] for a in ("updated","released")]
        d=int(new)-int(old)
        diff.append(d)
        for arm in answers:
            full,missing=[answers[arm][head,v] for v in ("full","missing")]
            assert full["page"]==sha(row["full"]) and missing["page"]==sha(row["missing"])
            if grades[head,arm]["full"]:
                assert all(FAMILY(c) in FAMILY(full["text"]) for c in (row["semantic"],row["phonetic"]))
                assert set(row["labels"])=={l for l in LABELS if FAMILY(l) in FAMILY(full["text"])}
        category={1:"first_gain",0:"first_shared_outcome",-1:"first_loss"}[d]
        if category not in manual_examples:
            manual_examples[category]=dict(head=head,quote=row["quote"],scripts=row["labels"],prompt=row["prompt"],
                **{arm:{v:answers[arm][head,v] for v in ("full","missing")} for arm in answers})
    indices=np.random.Generator(np.random.PCG64(612121)).integers(len(diff),size=(10000,len(diff)))
    interval=np.percentile(np.array(diff)[indices].sum(axis=1)/len(diff),[2.5,97.5])
    np.testing.assert_allclose(interval,result["paired"]["interval"],atol=1e-15)
    write(OUT/"audit.json",dict(result=sha(OUT/"result.json"),trainable_parameters=total,
        changed_parameters=changed,training_families=len(train_heads),training_images=len(train_pixels),
        independent_test_images=len(held_pixels),independent_interval=interval.tolist(),examples=manual_examples))


if __name__=="__main__":
    audit()
