"""Generate and score the native model on the existing 380 public QA requests."""
import argparse
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image
import torch

from radial.native_chat import restore
from radial.native_decode import generate_cached
from radial.native_glyph import prompt_ids
from research.public_qa_data import OUT, WORK, sha, write
from research.public_qa_score import grade


CAPS = {"mgsm": 256, "arc": 16, "xquad": 64, "xquad_image": 64}


def generate(checkpoint, out):
    reservation = json.loads((OUT / "reservation.json").read_bytes())
    inputs = WORK / "inputs.json"
    if sha(inputs) != reservation["inputs"]:
        raise ValueError("Input reservation changed")
    panel = json.loads(inputs.read_bytes())
    if [row["id"] for row in panel] != reservation["ids"]:
        raise ValueError("Input order differs from the reservation")

    torch.set_num_threads(1)
    model, tokenizer, state = restore(checkpoint)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    records = []
    for row in panel:
        picture = None
        if "image" in row:
            if sha(row["image"]) != row["image_sha"]:
                raise ValueError(f"Picture differs on {row['id']}")
            with Image.open(row["image"]) as source:
                picture = source.convert("L")
        messages = [("user", row["prompt"])]
        n = len(prompt_ids(tokenizer, messages))
        response, _ = generate_cached(model, tokenizer, messages, picture, CAPS[row["task"]])
        records.append(dict(id=row["id"], task=row["task"], reply=response["text"],
                            stop=response["stop"], ids=response["ids"], prompt_tokens=n,
                            cropped_prompt=n > model.cfg.context))
    seconds = time.monotonic() - started

    archive = out / "answers.jsonl.gz"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    tmp = archive.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(payload.encode(), mtime=0))
    tmp.replace(archive)
    return dict(step=state["step"], weights=state["weights"], inputs=reservation["inputs"],
                references=reservation["references"], answers=sha(archive), caps=CAPS,
                seconds=seconds, scorer=sha(Path(__file__).with_name("public_qa_score.py")))


def score_generated(out, emission):
    reservation = json.loads((OUT / "reservation.json").read_bytes())
    archive = out / "answers.jsonl.gz"
    if (emission["inputs"] != reservation["inputs"] or emission["references"] != reservation["references"]
            or sha(archive) != emission["answers"]
            or emission["scorer"] != sha(Path(__file__).with_name("public_qa_score.py"))):
        raise ValueError("Frozen public QA answers or scorer changed")
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        records = list(map(json.loads, stream))
    if [r["id"] for r in records] != reservation["ids"]:
        raise ValueError("Frozen answer order differs from the reservation")
    refs_path = WORK / "references.json"
    if sha(refs_path) != reservation["references"]:
        raise ValueError("Reference digest differs")
    references = json.loads(refs_path.read_bytes())
    grades = defaultdict(list)
    for r in records:
        grades[r["task"]].append({**grade(r, references[r["id"]]), "eos": r["stop"] == "eos",
                                  "cropped": r["cropped_prompt"]})
    tasks = {}
    for task, rows in grades.items():
        tasks[task] = dict(n=len(rows), exact=sum(r["hit"] for r in rows),
                           eos=sum(r["eos"] for r in rows), cropped=sum(r["cropped"] for r in rows))
        for key in ("character_f1", "last_number_correct"):
            if key in rows[0]:
                tasks[task][key] = sum(r[key] for r in rows) / len(rows)
    result = dict(step=emission["step"], weights=emission["weights"], inputs=emission["inputs"],
                  references=emission["references"], answers=emission["answers"], caps=emission["caps"],
                  tasks=tasks, seconds=emission["seconds"], scorer=emission["scorer"])
    write(out / "result.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def evaluate(checkpoint, out):
    score_generated(out, generate(checkpoint, out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output)
