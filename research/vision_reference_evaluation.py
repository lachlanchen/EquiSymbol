"""Measure the staged update and promote one checkpoint after source and retention checks."""
import fcntl
import gc
import json
import math
from pathlib import Path
import shutil
from statistics import mean

import torch
from radial.vision_chat import VisionChat, PROMOTED
from research.chat_assets import checksum
from research.train_vision_chat import correctness, load_image, records
from research.vision_data import WORK, atom, digest
from research.vision_reference_books import OUT, LOCAL, STAGE
from research.vision_retention_data import panel
from research.vision_retention_score import BOOK,write_responses
from research.vision_transfer import assess,sources


@torch.inference_mode()
def formation(chat, rows, private, label):
    raw = []
    for item in rows:
        loss,n = chat.loss(item["probe"],None,item["answer"])
        response=chat.answer(item["probe"],None,120)
        raw.append(dict(group=item["family"],head=item["head"],address=item["address"],
            tokens=n,bits=float(loss)/math.log(2),f2=correctness("translation",response["text"],item["answer"]),
            output=response,reference=digest(item["answer"].encode())))
    atom(private/f"{label}-formation.json",raw)
    return dict(n=len(raw),bits=mean(r["bits"] for r in raw),f2=mean(r["f2"] for r in raw),
        eos=sum(r["output"]["stop"]=="eos" for r in raw),cases=[
            {**{k:r[k] for k in ("head","address","tokens","bits","f2","reference")},
             "output":digest(r["output"]["text"].encode())} for r in raw])


def main():
    torch.set_num_threads(2)
    prep=json.loads((OUT/"preparation.json").read_text())
    key=prep["train"]["sha256"]
    public=Path("evidence/multimodal")
    original=WORK/"rounds"/BOOK/"candidate.safetensors"
    work=LOCAL/"rounds"/key
    training_result=STAGE/public/"rounds"/key/"result.json"
    result=json.loads(training_result.read_text())
    candidate=work/"candidate.safetensors"
    if checksum(original)!=prep["parent"] or result["bindings"]["parent"]!=prep["parent"] or checksum(candidate)!=result["candidate"]:
        raise ValueError("Training lineage changed")
    held=LOCAL/"reference-books/formation-test.jsonl"
    if checksum(held)!=prep["test"]:
        raise ValueError("Private source evaluation changed")
    prev=json.loads((public/"rounds"/BOOK/"result.json").read_text())
    old_source=next(p for p in (WORK/"intake").glob("*.held.jsonl") if checksum(p)==prev["bindings"]["intake_validation"])
    if (OUT/"decision.json").exists():
        decision=json.loads((OUT/"decision.json").read_text())
    else:
        metrics={}
        for label,weights in (("parent",original),("candidate",candidate)):
            torch.manual_seed(20261211)
            chat=VisionChat("cuda",weights)
            f=formation(chat,records(held),work,label)
            with torch.inference_mode():
                losses=[float(chat.loss(r["prompt"],load_image(r),r["answer"])[0])/math.log(2) for r in records(old_source)]
            if label=="candidate":
                dataset,_=panel()
                write_responses(chat,dataset,work/"reading.json")
                reading=json.loads((work/"reading.json").read_text())["scores"]
                transfer=assess(chat,sources())
                atom(work/"transfer.json",transfer)
                general=dict(belebele={l:sum(r["both"] for r in transfer["reading"] if r["lang"]==l)
                            for l in ("eng_Latn","zho_Hans")},heads=sum(r["head_hit"] for r in transfer["seals"]),
                            entries=sum(r["full_hit"] for r in transfer["seals"]),wiki=mean(r["bits_per_token"] for r in transfer["wiki"]))
                scope="你能解释古文字「休」的早期字形为什么有休息的意思吗？"
                diagnostic=chat.answer(scope,None,100)
            else:
                reading=json.loads((public/"retention/book.json").read_text())["scores"]
            metrics[label]=dict(formation=f,previous_book_bits=mean(losses),reading=reading)
            del chat
            gc.collect()
            torch.cuda.empty_cache()
        b,a=metrics["parent"],metrics["candidate"]
        gates=dict(normal=result["decision"]["accepted"],
                   formation_loss=a["formation"]["bits"]<b["formation"]["bits"],
                   formation_free=a["formation"]["f2"]>=b["formation"]["f2"],
                   previous=a["previous_book_bits"]<=b["previous_book_bits"]+.25,
                   xquad=a["reading"]["dev"]["xquad_f1"]>=b["reading"]["dev"]["xquad_f1"]-.03,
                   numeric=a["reading"]["dev"]["numeric_both"]>=15)
        accepted=all(gates.values())
        decision=dict(protocol=prep["protocol"],preparation=checksum(OUT/"preparation.json"),stage=checksum(training_result),
            evaluator=checksum(Path(__file__)),parent=prep["parent"],candidate=result["candidate"],metrics=metrics,
            transfer=general,transfer_receipt=checksum(work/"transfer.json"),diagnostic=dict(prompt=scope,reply=diagnostic),
            gates=gates,accepted=accepted)
        atom(OUT/"decision.json",decision)
    if decision["candidate"]!=checksum(candidate):
        raise ValueError("Candidate changed since evaluation")
    if decision["accepted"]:
        if checksum(PROMOTED) not in (decision["parent"],decision["candidate"]):
            raise ValueError("Live model advanced while this update was staged")
        tmp=PROMOTED.with_suffix(".promoting")
        shutil.copyfile(candidate,tmp)
        tmp.replace(PROMOTED)
    # Make the final decision visible to the ordinary trainer. Private source and
    # previous training state remain addressable for later deduplication and replay.
    for source,dest in ((work,WORK/"rounds"/key),(held.parent.parent/"queue/reference-books.jsonl",WORK/"queue/reference-books.jsonl"),
                        (LOCAL/"intake/reference-books.held.jsonl",WORK/"intake/reference-books.held.jsonl")):
        if dest.exists() and dest.resolve()!=source.resolve():
            raise ValueError("Different delivery already occupies this name")
        if not dest.exists() and dest.parent.name!="queue":
            dest.symlink_to(source.resolve())
    result["decision"]={**result["decision"],"original_rule":result["decision"]["accepted"],
                        "accepted":decision["accepted"],"reference_books":decision["gates"]}
    result["extended_assessment"]=checksum(OUT/"decision.json")
    atom(public/"rounds"/key/"result.json",result)
    queue=WORK/"queue/reference-books.jsonl"
    if not queue.exists():
        queue.symlink_to((LOCAL/"queue/reference-books.jsonl").resolve())
    print(json.dumps(dict(accepted=decision["accepted"],gates=decision["gates"],sha=checksum(PROMOTED))),flush=True)


if __name__=="__main__":
    with (LOCAL/"reference-books/evaluation.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        main()
