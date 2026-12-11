"""Replay the complete sealed bilingual and English instruction panels on the table adapter."""
import fcntl
import gzip
import json
import os
import random
import sys
from collections import Counter
import torch
from radial.long_vision import LongVisionChat
from research.dialogue_stage_data import EVAL,FILENAME,LOCAL,OUT as HUMAN
from research.public_qa_data import OUT as FIRST,WORK,data,sha,write
from research.public_qa_run import CAPS,CONTROLS,generate
from research.public_qa_score import grade,paired
from research.public_qa_choice_audit import choice
from research.table_reasoning_data import ROOT,OUT
from research.vision_paths import gpu_lock

@torch.inference_mode()
def run():
    fit=json.loads((OUT/"fit.json").read_bytes())
    assert sha(ROOT/"table.safetensors")==fit["checkpoint"]
    reservation=json.loads((FIRST/"reservation.json").read_bytes())
    human=json.loads((HUMAN/"sources.json").read_bytes())
    if sha(WORK/"inputs.json")!=reservation["inputs"] or sha(LOCAL/"ifeval.json")!=human["inputs"]:raise ValueError("Panel changed")
    rows=json.loads((WORK/"inputs.json").read_bytes())+json.loads((LOCAL/"ifeval.json").read_bytes())
    chat=LongVisionChat("cuda",CONTROLS/"natural-formation.safetensors",ROOT/"table.safetensors")
    chat.processor.tokenizer.padding_side="left";CAPS["ifeval"]=512
    output={};times={}
    for task in sorted({r["task"] for r in rows}):
        group=sorted((r for r in rows if r["task"]==task),key=lambda r:len(r["prompt"]))
        bs=4 if task=="xquad_image" else 12
        times[task]=0.
        for i in range(0,len(group),bs):
            batch,sec=generate(chat.model,chat.processor,group[i:i+bs])
            output.update({x["id"]:x for x in batch});times[task]+=sec
        print("retention",task,len(group),round(times[task],1),flush=True)
    p=OUT/"general.jsonl.gz"
    p.write_bytes(gzip.compress("".join(json.dumps(output[r["id"]],ensure_ascii=False)+"\n" for r in rows).encode(),mtime=0))
    write(OUT/"general-freeze.json",dict(archive=sha(p),checkpoint=fit["checkpoint"],first=sha(FIRST/"reservation.json"),
      human=sha(HUMAN/"sources.json"),times=times,runner=sha(__file__)))

def score():
    pin=json.loads((OUT/"general-freeze.json").read_bytes())
    p=OUT/"general.jsonl.gz"
    assert sha(p)==pin["archive"]
    records=list(map(json.loads,gzip.decompress(p.read_bytes()).splitlines()))
    refs=json.loads((WORK/"references.json").read_bytes())
    assert sha(WORK/"references.json")==json.loads((FIRST/"reservation.json").read_bytes())["references"]
    baseline=json.loads((HUMAN/"freeze.json").read_bytes())
    src=HUMAN/"dialogue.jsonl.gz";assert sha(src)==baseline["archives"]["dialogue"]
    previous={r["id"]:r for r in map(json.loads,gzip.decompress(src.read_bytes()).splitlines())}
    sys.path[:0]=[str(WORK/"deps"),str(EVAL.parent)]
    from instruction_following_eval import evaluation_lib
    from langdetect import DetectorFactory
    DetectorFactory.seed=0;random.seed(20261211)
    questions={"ifeval/"+str(r.key):r for r in evaluation_lib.read_prompt_list(str(EVAL/FILENAME))}
    arc={r["id"]:r for r in data() if r["task"]=="arc"}
    summary={}
    for task in sorted({r["task"] for r in records}):
        rows=[r for r in records if r["task"]==task]
        def hits(rs):
            if task=="ifeval":
                return [evaluation_lib.test_instruction_following_strict(questions[x["id"]],{questions[x["id"]].prompt:x["reply"]}).follow_all_instructions for x in rs]
            return [grade(x,refs[x["id"]])["hit"] for x in rs]
        a=hits(rows);b=hits([previous[r["id"]] for r in rows])
        summary[task]=dict(n=len(a),correct=sum(a),vs_dialogue=paired(a,b),caps=sum(r["stop"]=="cap" for r in rows))
        if task=="arc":
            summary[task]["identifiable_choice"]=sum(r["stop"]=="eos" and choice(r["reply"],arc[r["id"]]["options"])[0] in refs[r["id"]] for r in rows)
        if task=="mgsm":
            summary[task]["last_number"]=sum(grade(r,refs[r["id"]])["last_number_correct"] for r in rows)
    write(OUT/"general-retention.json",dict(freeze=sha(OUT/"general-freeze.json"),scores=summary))
    print({t:g["correct"] for t,g in summary.items()})
if __name__=="__main__":
    if sys.argv[1:]==["score"]:score()
    else:
        lock=gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run();score()
