"""Measure the new checkpoint against the original 64-article reading failure."""
import argparse
import gzip
import json
from pathlib import Path

import torch

from research.assess_native_copy import answers, score
from research.native_copy_data import PUBLIC as COPY_DATA, WORK as COPY
from research.native_glyph_data import put, read, sha
from research.public_qa_score import grade
from research.train_native_grounded import PIN, PUBLIC, WORK


def replay(pin):
    torch.set_num_threads(1)
    folder = WORK/"terminal"
    if sha(folder/"model.safetensors")!=pin or read(folder/"release.json")["parent"]!=PIN:
        raise ValueError("Training release differs from the nominated model")
    roster = COPY/"held.json"
    if sha(roster)!=read(COPY_DATA/"data.json")["files"]["held.json"]:
        raise ValueError("Original test roster differs")
    cases = read(roster)
    base = Path("evidence/native-balanced-v1")
    parent = base/"article-answers.jsonl.gz"
    if sha(parent)!=read(base/"selection.json")["article_replies"]["answers"]:
        raise ValueError("Original model outputs differ")
    out = PUBLIC/"old-reading"
    out.mkdir(exist_ok=True,parents=True)
    generated = out/"answers.jsonl.gz"
    meta = answers(folder,generated,cases)
    if meta["weights"]!=pin:
        raise ValueError("Predictions belong to a different model")
    baseline,_ = score(parent,cases)
    candidate,_ = score(generated,cases)
    def rows(path):
        return {(r["id"],r["view"]):r for r in map(json.loads,gzip.decompress(path.read_bytes()).splitlines())}
    old,new = rows(parent),rows(generated)
    examples = {}
    for case in cases:
        for question in case["questions"]:
            qid = question["id"]
            a,b = old[qid,"original"],new[qid,"original"]
            swapped = new.get((qid,"exchanged"))
            def exact(row):
                return grade(dict(task="xquad",reply=row["text"],stop=row["stop"]),question["answers"])["hit"]
            label = None
            if exact(b) and not exact(a) and swapped and not exact(swapped):
                label = "gain"
            elif not exact(b):
                label = "miss"
            if label:
                examples.setdefault(case["lang"]+"-"+label,dict(id=qid,key=case["key"],source=case["article"],
                    question=question["question"],references=question["answers"],actual=b["text"],parent=a["text"],
                    stop=b["stop"],exchanged=swapped["text"] if swapped else None))
    put(out/"result.json",dict(weights=pin,parent=PIN,panel=sha(roster),receipt=meta,baseline=baseline,
        candidate=candidate,examples=examples,scope="Repeated evaluation on previously tested articles"))
    print(candidate,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha256")
    replay(parser.parse_args().sha256)
