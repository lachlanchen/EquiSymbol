"""Apply the original IFEval checkers to sealed replies from three backends."""
import gzip
import json
import random
import sys
import numpy as np
from research.dialogue_stage_data import EVAL,FILENAME,FIRST,LOCAL,OUT,WORK,sha,write
from research.public_qa_score import grade,paired


def ci_mean(values):
    x=np.array(values)
    rng=np.random.default_rng(20261211)
    return dict(mean=float(x.mean()),ci95=np.quantile(x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1),[.025,.975]).tolist())

def main():
    sys.path[:0]=[str(WORK/"deps"),str(EVAL.parent)]
    from langdetect import DetectorFactory
    from instruction_following_eval import evaluation_lib as official
    DetectorFactory.seed=0
    random.seed(20261211)
    source=json.loads((OUT/"sources.json").read_bytes());freeze=json.loads((OUT/"freeze.json").read_bytes())
    assert sha(OUT/"training.json")==freeze["training"] and sha(OUT/"sources.json")==freeze["sources"]
    assert sha(OUT/"likelihood.json")==freeze["likelihood"] and sha(EVAL/FILENAME)==source["original_ifeval"]
    assert all(sha(EVAL/k)==v for k,v in source["reference_code"].items())
    roster=source["ifeval_ids"]
    prompts={"ifeval/"+str(v.key):v for v in official.read_prompt_list(str(EVAL/FILENAME))}
    byarm={}
    grades={}
    conditions={}
    for k,pin in freeze["archives"].items():
        archive=OUT/(k+".jsonl.gz")
        assert sha(archive)==pin
        rs={r["id"]:r for r in map(json.loads,gzip.decompress(archive.read_bytes()).splitlines())}
        byarm[k]=rs
        assert set(roster)=={i for i in rs if i.startswith("ifeval/")}
        strict,loose,stopped,ins,caps=[],[],[],[],[]
        for i in roster:
            p=prompts[i]
            r=rs[i]
            mapping={p.prompt:r["reply"]}
            s=official.test_instruction_following_strict(p,mapping)
            # Deterministic classifier and fallback parameters when a published checker uses RNG.
            l=official.test_instruction_following_loose(p,mapping)
            strict.append(s.follow_all_instructions)
            loose.append(l.follow_all_instructions)
            stopped.append(s.follow_all_instructions and r["stop"]=="eos")
            ins.extend(s.follow_instruction_list)
            caps.append(r["stop"]=="cap")
        grades[k]=dict(strict=strict,loose=loose,stopped=stopped)
        conditions[k]=dict(n=len(roster),strict=sum(strict),loose=sum(loose),stopped_strict=sum(stopped),
                 instructions=len(ins),instructions_correct=sum(ins),caps=sum(caps))
    likelihood=json.loads((OUT/"likelihood.json").read_bytes())
    lsummary={}
    for k,rows in likelihood.items():
        assert [r["id"] for r in rows]==source["validation_ids"]
        n=sum(r["tokens"] for r in rows)
        lsummary[k]=dict(target_tokens=n,conversations=len(rows),
            full_bits_per_token=sum(r["full_bits"] for r in rows)/n,
            last_bits_per_token=sum(r["last_bits"] for r in rows)/n,
            full_minus_last_family=ci_mean([(r["full_bits"]-r["last_bits"])/r["tokens"] for r in rows]))
    delta=[(a["full_bits"]-b["full_bits"])/a["tokens"] for a,b in zip(likelihood["dialogue"],likelihood["trained5760"],strict=True)]
    first=json.loads((FIRST/"reservation.json").read_bytes())
    assert sha(WORK/"references.json")==first["references"]
    refs=json.loads((WORK/"references.json").read_bytes())
    previous={k:{} for k in ["stock","release3000","trained5760","half5760","dialogue"]}
    f=json.loads((FIRST/"freeze.json").read_bytes())
    assert sha(FIRST/"checkpoints.json")==f["checkpoints"]
    for k in previous:
        if k=="dialogue":
            records=[byarm[k][i] for i in first["ids"]]
        else:
            p=FIRST/(k+".jsonl.gz")
            assert sha(p)==f["answers"][k]
            records=list(map(json.loads,gzip.decompress(p.read_bytes()).splitlines()))
        assert [r["id"] for r in records]==first["ids"]
        for r in records:
            g=grade(r,refs[r["id"]])
            previous[k].setdefault(r["task"],[]).append(g)
    replay={}
    for task,gs in previous["dialogue"].items():
        hits=[g["hit"] for g in gs]
        replay[task]=dict(n=len(gs),correct=sum(hits),comparisons={k:paired(hits,[g["hit"] for g in tasks[task]]) for k,tasks in previous.items() if k!="dialogue"})
        for field in ("last_number_correct","character_f1"):
            if field in gs[0]:replay[task][field]=float(np.mean([g[field] for g in gs]))
    contrasts={k:{s:paired(grades["dialogue"][s],grades[k][s]) for s in ("strict","stopped")} for k in ["stock","trained5760"]}
    result=dict(freeze=sha(OUT/"freeze.json"),ifeval=conditions,contrasts=contrasts,held_replies=lsummary,
       full_reply_change=ci_mean(delta),external_replay=replay,
       deployment_gate=all(replay[t]["comparisons"][a]["ci95"][0]>-.05 for t in replay for a in ("stock","release3000"))
         and any(replay[t]["comparisons"]["release3000"]["ci95"][0]>0 for t in replay)
         and contrasts["trained5760"]["strict"]["ci95"][0]>0)
    write(OUT/"scores.json",result)
    write(OUT/"ifeval-grades.json",dict(ids=roster,grades=grades))
    print(conditions,{t:x["correct"] for t,x in replay.items()},lsummary)
if __name__=="__main__":
    main()
