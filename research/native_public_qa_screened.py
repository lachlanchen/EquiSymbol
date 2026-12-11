"""Recount the public questions whose complete source strings escaped the exposure screen."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from research.public_qa_data import OUT, WORK, sha, write
from research.public_qa_score import grade


def recount(directory, reading_screen=None):
    result=json.loads((directory/"result.json").read_bytes())
    reservation=json.loads((OUT/"reservation.json").read_bytes())
    screen=Path("evidence/native-glyph-v1/question-exposure.json")
    exposure=json.loads(screen.read_bytes())
    if exposure["reservation"]!=sha(OUT/"reservation.json") or result["inputs"]!=reservation["inputs"]:
        raise ValueError("Question reservation differs")
    if sha(directory/"answers.jsonl.gz")!=result["answers"] or sha(WORK/"references.json")!=result["references"]:
        raise ValueError("Original answers or references differ")
    refs=json.loads((WORK/"references.json").read_bytes())
    seen={case for fields in exposure["hits"].values() for case, field in fields}
    screens = {"screen": sha(screen)}
    if reading_screen is not None:
        extra = json.loads(reading_screen.read_bytes())
        if extra["reservation"] != exposure["reservation"] or extra["original_screen"] != sha(screen):
            raise ValueError("Reading-training screen differs from the base reservation")
        seen.update(case for case, field in extra["hits"])
        screens["reading_screen"] = sha(reading_screen)
    groups=defaultdict(list)
    with gzip.open(directory/"answers.jsonl.gz","rt") as f:
        for row in map(json.loads,f):
            clean=row["id"].removesuffix("/image") not in seen
            groups[(row["task"],"unmatched" if clean else "source_match")].append(grade(row,refs[row["id"]]))
    totals={}
    for (task,case),rows in groups.items():
        totals.setdefault(task,{})[case]={"n":len(rows),"exact":sum(r["hit"] for r in rows)}
        if "character_f1" in rows[0]:
            totals[task][case]["character_f1"]=sum(r["character_f1"] for r in rows)/len(rows)
    write(directory/"exposure-scores.json",dict(**screens,predictions=result["answers"],totals=totals))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--reading-screen",type=Path)
    args=parser.parse_args()
    recount(args.directory,args.reading_screen)
