"""Recount the frozen releases from the edition, raw replies and token stops."""
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from radial.vision_chat import BASE
from research import character_chat_data as first
from research import character_chat_refit as second
from research.formation_views import FAMILY, LABELS
from research.public_qa_data import sha, write
from research.vision_bridge_data import read
from research.vision_paths import ilm_root


def audit(trial):
    out=trial.OUT
    result=read(out/"result.json")
    freeze=read(out/"freeze.json")
    assert sha(out/"freeze.json")==result["freeze"]
    for file, digest in freeze["files"].items():
        assert sha(out/file)==digest
    roster=read(trial.LOCAL/"roster.json")
    grades={(r["arm"],r["group"],r["head"]):r for r in read(out/"grades.json")}
    heads={r["head"] for rows in roster.values() for r in rows}
    with gzip.open(ilm_root()/"datasets/ilm_etym/zh/shuowen.jsonl.gz","rt") as src:
        edition={e["id"]:e for e in map(json.loads,src) if e["char"] in heads}
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    eos=read(Path(BASE)/"generation_config.json")["eos_token_id"]
    eos=set(eos if isinstance(eos,list) else [eos])
    roles={}
    examples={}
    evidence_reasons={}
    for arm in ("candidate","incumbent","specialist"):
        replies=read(out/(arm+".json"))
        for a in [*replies["answers"],*replies["controls"].values()]:
            assert tok.decode(a["ids"],skip_special_tokens=True)==a["text"]
            assert (a["stop"]=="eos")==(a["ids"][-1] in eos)
        index={(r["group"],r["head"],r["view"]):r for r in replies["answers"]}
        for group, rows in roster.items():
            if arm=="specialist" and group!="original":
                continue
            sums=Counter()
            explicit=0
            for r in rows:
                entry=edition[r["xu_id"]]
                assert entry["char"]==r["head"] and entry["text"]==r["quote"]
                assert r["semantic"] in entry["semantic"] and r["phonetic"] in entry["phonetic"]
                grade=grades[arm,group,r["head"]]
                assert grade["both"]==(grade["full"] and grade["missing"])
                sums.update({k:grade[k] for k in ("full","missing","both")})
                full,missing=[index[group,r["head"],v] for v in ("full","missing")]
                for reply,view in ((full,"full"),(missing,"missing")):
                    assert reply["page"]==sha(r[view])
                if grade["missing"]:
                    normalized=FAMILY(missing["text"])
                    explicit+=int(any(t in normalized for t in ("释文","说文","依据","构形","字源","文字说明","资料不足")))
                if grade["full"]:
                    assert all(FAMILY(char) in FAMILY(full["text"]) for char in (r["semantic"],r["phonetic"]))
                    assert set(r["labels"])=={l for l in LABELS if FAMILY(l) in FAMILY(full["text"])}
                if arm=="candidate" and group=="fresh":
                    key="first_joint_hit" if grade["both"] else "first_joint_miss"
                    if key not in examples:
                        examples[key]=dict(head=r["head"],edition_id=r["xu_id"],quote=r["quote"],scripts=r["labels"],
                            full=full["text"],missing=missing["text"],full_correct=grade["full"],missing_correct=grade["missing"])
                if arm=="candidate":
                    roles[(group,r["prompt"],"families")]=roles.get((group,r["prompt"],"families"),0)+1
                    roles[(group,r["prompt"],"joint")]=roles.get((group,r["prompt"],"joint"),0)+grade["both"]
                    roles[(group,r["prompt"],"selected")]=roles.get((group,r["prompt"],"selected"),0)+(full.get("reading_mode")=="character_formation")
            evidence_reasons.setdefault(group,{})[arm]=explicit
            assert dict(sums)==result["totals"][group][arm]
    routes=read(out/"routes.json")
    dd=np.array([int(grades["candidate","fresh",r["head"]]["both"])-int(grades["incumbent","fresh",r["head"]]["both"]) for r in roster["fresh"]])
    draws=np.random.Generator(np.random.PCG64(612120)).integers(len(dd),size=(10000,len(dd)))
    ci=np.percentile(dd[draws].sum(axis=1)/len(dd),[2.5,97.5])
    np.testing.assert_allclose(ci,result["paired"]["interval"],rtol=0,atol=1e-15)
    write(out/"audit.json",dict(result=sha(out/"result.json"),examples=examples,explicit_missing=evidence_reasons,
        families_by_question=[dict(group=g,question=q, families=roles[g,q,"families"],correct_pairs=roles[g,q,"joint"],
                                   formation_reader=roles[g,q,"selected"]) for g,q,k in roles if k=="families"],
        distractor_checks=sum(len(r["modes"]) for r in routes["distractions"]),
        general_pages=len(routes["general"]),general_intents=sum(len(r["modes"]) for r in routes["general"]),
        independent_interval=ci.tolist(),raw_answers=sum(len(read(out/(a+".json"))["answers"]) for a in ("candidate","incumbent","specialist"))))


if __name__=="__main__":
    audit(first)
    audit(second)
