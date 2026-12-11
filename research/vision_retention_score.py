"""Evaluate one prompt-independent residual strength against the original and book checkpoints."""
import fcntl
import gc
import json
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file, save_file
from radial.vision_chat import VisionChat,PROMOTED
from research.chat_assets import checksum
from research.train_vision_chat import PUBLIC,correctness,evaluate,records
from research.vision_data import WORK,atom
from research.vision_owner import PROJECT_LOCK
from research.vision_printed_language import evaluate_pictures
from research.vision_retention_data import PUBLIC as OUT,comparison,numeric,panel,reservation

BOOK="7587d89bbd94bed4fa289785256a4ec1ecb702d42bfbd45c928c907059be3334"


def scale(source,output):
    family=load_file(str(source))
    names={"lm_head.group.weight","lm_head.slot.weight","lm_head.gain","model.language_model.embed_tokens.visual.weight"}
    names.update(k for k in family if k.endswith((".q_proj.up.weight",".v_proj.up.weight")))
    if len(names)!=20 or not names.issubset(family):
        raise ValueError("Unexpected lexical residual branches")
    scaled={k:(v*.5 if k in names else v) for k,v in family.items()}
    save_file(scaled,str(output))
    return sorted(names)


def scores(rows):
    data={}
    for split in ("dev","test"):
        part=[r for r in rows if r["split"]==split]
        nums=[r for r in part if r["task"]=="conversion"]
        passages=[r for r in part if r["task"]=="xquad"]
        en={r["id"]:r["exact"] for r in nums if r["lang"]=="en"}
        zh={r["id"]:r["exact"] for r in nums if r["lang"]=="zh"}
        if en.keys()!=zh.keys() or len(en)!=16 or len(passages)!=48:
            raise ValueError("Mismatched assessment pairs")
        data[split]=dict(numeric_both=sum(en[k] and zh[k] for k in en),numeric_en=sum(en.values()),numeric_zh=sum(zh.values()),
            xquad_f1=mean(r["f1"] for r in passages),xquad_exact=sum(r["exact"] for r in passages),
            xquad_by_language={lang:dict(f1=mean(r["f1"] for r in passages if r["lang"]==lang),
                     exact=sum(r["exact"] for r in passages if r["lang"]==lang)) for lang in ("en","zh")})
    return data


def write_responses(chat,dataset,output):
    rows=[]
    for r in dataset:
        a=chat.answer(r["prompt"],None,32 if r["task"]=="conversion" else 48)
        f1,hit=(None,numeric(a["text"],r["answers"])) if r["task"]=="conversion" else comparison(a["text"],r["answers"],r["lang"])
        rows.append(dict(**{k:r[k] for k in ("id","family","task","lang","split")},output=a,f1=f1,exact=bool(hit)))
    atom(output,dict(rows=rows,scores=scores(rows)))


def main():
    torch.set_num_threads(2)
    if (OUT/"result.json").exists():
        return
    dataset,files=panel()
    reg=OUT/"roster.json"
    if json.loads(reg.read_text())!=reservation(dataset,files):
        raise ValueError("Retention inputs changed")
    work=WORK/"retention"
    work.mkdir(exist_ok=True)
    book=WORK/"rounds"/BOOK/"candidate.safetensors"
    parent=json.loads((PUBLIC/"rounds"/BOOK/"result.json").read_text())
    if checksum(book)!=parent["candidate"] or not parent["decision"]["accepted"]:
        raise ValueError("Book model differs from the registered starting point")
    mix=work/"half.safetensors"
    names=scale(book,mix)
    summary={}
    for label,weight in (("original",None),("book",book),("half",mix)):
        torch.manual_seed(20261211)
        chat=VisionChat("cuda",weight)
        dest=OUT/(label+".json")
        write_responses(chat,dataset,dest)
        summary[label]=json.loads(dest.read_text())["scores"]
        if label=="half":
            held=list((WORK/"intake").glob("*.held.jsonl"))
            expected=parent["bindings"]["intake_validation"]
            specific=next(p for p in held if checksum(p)==expected)
            rows=records(WORK/"validation.jsonl")+records(specific)
            atom(work/"general-dev.json",evaluate(chat,rows,False))
            evaluate_pictures(chat,rows,work/"printed-dev.json",correctness)
            # Keep the original exploratory prompts out of the deployment decision.
            from research.evaluate_compact_reading import FREE
            atom(OUT/"half-free.json",[dict(prompt=q,reply=chat.answer(q,None,120)) for q in FREE])
        del chat
        gc.collect()
        torch.cuda.empty_cache()
    before=json.loads((WORK/"rounds"/BOOK/"development-after.json").read_text())["domains"]
    after=json.loads((work/"general-dev.json").read_text())["domains"]
    deltas={k:after[k]["bits"]-before[k]["bits"] for k in before}
    general=[v for k,v in deltas.items() if k!="new_material"]
    visual=sum(after[k]["free_score_sum"]-before[k]["free_score_sum"] for k in ("chart","science"))
    typed=(after["translation"]["free_score_sum"]-before["translation"]["free_score_sum"])/24
    printed=json.loads((work/"printed-dev.json").read_text())["mean_chrf"]-json.loads((WORK/"rounds"/BOOK/"printed-development-after.json").read_text())["mean_chrf"]
    gate=dict(loss=max(general)<=.2 and mean(general)<=.1,book=deltas["new_material"]<=.25,
              translation=min(typed,printed)>=-.03,vision=visual>=-1)
    for split in ("dev","test"):
        n=summary["half"][split]
        gate[split]=bool(n["numeric_both"]>summary["book"][split]["numeric_both"] and
                         n["numeric_both"]>=summary["original"][split]["numeric_both"]-1 and
                         n["xquad_f1"]>=summary["book"][split]["xquad_f1"]-.03)
    success=all(gate.values())
    if success:
        if checksum(PROMOTED) not in (checksum(book),checksum(mix)):
            raise ValueError("Serving model was superseded")
        tmp=PROMOTED.with_suffix(".tmp")
        tmp.write_bytes(mix.read_bytes())
        tmp.replace(PROMOTED)
    atom(OUT/"result.json",dict(roster=checksum(reg),method=checksum(Path(__file__)),parent=checksum(book),candidate=checksum(mix),
        strength=.5,scaled=names,models=summary,reference_bits_delta=deltas,visual_change=visual,typed_change=typed,
        printed_change=printed,gate=gate,promoted=success,files={p.name:checksum(p) for p in OUT.glob("*.json")}))


if __name__=="__main__":
    with PROJECT_LOCK.open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        main()
