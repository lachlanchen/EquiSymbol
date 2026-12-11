"""Generate article answers and retention controls from the normal decoded outputs."""
import fcntl
import gc
from pathlib import Path
from time import monotonic

import torch
from radial.vision_chat import PROMOTED
from radial.vision_evidence import EvidenceChat
from radial.vision_paired_reader import EARLIER, PairedReader
from research.chat_assets import checksum
from research.train_vision_chat import correctness, load_image
from research.vision_data import WORK, atom
from research.vision_formation_pages import PRIVATE as BOOKS
from research.vision_grounded_data import load, rows
from research.vision_grounded_evaluation import picture
from research.vision_paired_data import PRIVATE, PUBLIC, ROUTER
from research.vision_paired_gate import fit as fit_gate
from research.vision_paths import gpu_lock
from research.vision_printed_language import evaluate_pictures


def run(name):
    roster = PRIVATE / "test.json"
    if checksum(roster) != load(PUBLIC/"reservation.json")["files"]["test"]:
        raise ValueError("Test families changed")
    released = name=="released"
    chat = EvidenceChat("cuda",PROMOTED,EARLIER) if released else PairedReader("cuda",PROMOTED)
    start = monotonic()
    output = []
    for row in load(roster):
        images = [picture(WORK/"images"/row[k],row[k]) for k in ("image","donor")]
        questions = []
        for i,q in enumerate(row["questions"]):
            reply = chat.answer(q["prompt"],images[0],64)
            exchange = chat.answer(q["prompt"],images[1],64) if i==0 else None
            questions.append(dict(id=q["id"],matched=reply,exchanged=exchange))
        output.append(dict(group=row["group"],corpus=row["corpus"],image=row["image"],donor=row["donor"],questions=questions))
        if len(output)%16==0:
            print(name,len(output),"articles",flush=True)
    seconds = monotonic()-start
    atom(PRIVATE/(name+".json"),dict(seconds=seconds,answers=output))
    if not released:
        refs = load(BOOKS/"outputs.json")
        previous = load(WORK/"page-utility/book-answers.json")
        prior = {r["input"]:r for r in previous}
        retained = []
        for r in refs:
            if r["arm"]=="page":
                key=r["input"]
                reply=chat.answer(r["prompt"],picture(BOOKS/(key+".png"),key),144)
                old=prior[key]["output"]
                retained.append(dict(source=key,same=(old["ids"],old["stop"])==(reply["ids"],reply["stop"]),route=reply["evidence"]["selected"]))
        dev=rows(WORK/"validation.jsonl")
        visual=[]
        for r in dev:
            if r["task"] in ("chart","science"):
                reply=chat.answer(r["prompt"],load_image(r),40)
                visual.append(dict(group=r["group"],score=correctness(r["task"],reply["text"],r["answer"]),route=reply["evidence"]["selected"]))
        evaluate_pictures(chat,dev,PRIVATE/"printed.json",correctness)
        atom(PRIVATE/"retention.json",dict(books=retained,visual=visual,printed=load(PRIVATE/"printed.json")["mean_chrf"]))
    from research.vision_paired_layout import evaluate as evaluate_layout
    evaluate_layout(chat,name)
    del chat
    gc.collect()
    torch.cuda.empty_cache()


def main():
    if not (PUBLIC/"gate.json").exists():
        fit_gate()
        gc.collect()
        torch.cuda.empty_cache()
    if load(PUBLIC/"gate.json")["weights"]!=checksum(ROUTER):
        raise ValueError("Gate changed after calibration")
    for arm in ("released","paired"):
        if not (PUBLIC/(arm+"-layout.json")).exists() or not (PRIVATE/(arm+".json")).exists() or (arm=="paired" and not (PRIVATE/"retention.json").exists()):
            run(arm)
    files=("released.json","paired.json","retention.json","printed.json","released-layout.json","paired-layout.json")
    atom(PUBLIC/"freeze.json",dict(files={f:checksum(PRIVATE/f) for f in files},
        timings={arm:load(PRIVATE/(arm+".json"))["seconds"] for arm in ("released","paired")},
        reservation=checksum(PUBLIC/"reservation.json"),fit=checksum(PUBLIC/"fit.json"),gate=checksum(PUBLIC/"gate.json"),
        runtime=checksum(Path("radial/vision_paired_reader.py"))))


if __name__=="__main__":
    with gpu_lock().open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if torch.cuda.device_count()!=1:
            raise ValueError("Expose one GPU")
        torch.set_num_threads(2)
        if not (PUBLIC/"freeze.json").exists():
            main()
