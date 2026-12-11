"""Compare the same question with its EPUB entry, another entry and no image."""
import argparse
import fcntl
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from bs4 import BeautifulSoup
from PIL import Image

from research.chat_assets import checksum
from research.vision_data import atom, digest
from research.vision_paths import gpu_lock
from research.vision_printed_language import render
from research.vision_reference_books import OUT, LOCAL

PUBLIC = OUT / "pictured"
PRIVATE = LOCAL / "reference-books/pictured"
ARMS = ("page", "exchanged", "absent")


def load(path):
    return json.loads(path.read_text())


def targets():
    path = LOCAL / "reference-books/formation-test.jsonl"
    if checksum(path) != load(OUT / "preparation.json")["test"]:
        raise ValueError("Book roster changed")
    return [json.loads(line) for line in path.read_text().splitlines()]


def excerpt(archive, target):
    member, index = target["address"].split("#heading-")
    dom = BeautifulSoup(archive.read(member), "html.parser")
    head = dom.find_all("h3")[int(index)]
    if not head.get_text(strip=True).startswith(target["head"]):
        raise ValueError("Mismatched entry")
    lines = [head.get_text(strip=True)]
    found = False
    for node in head.find_next_siblings():
        if node.name in ("h1", "h2", "h3") or node.strong and node.strong.get_text(strip=True) == "例文":
            break
        if node.name != "p":
            continue
        for note in node.select("a.Note, sup"):
            note.decompose()
        if node.strong and node.strong.get_text(strip=True) == "构成":
            if node.get_text(strip=True).removeprefix("构成").strip(" ：:") != target["answer"]:
                raise ValueError("Formation field differs from the bound edition")
            found = True
        for graphic in node.select("mark"):
            graphic.replace_with("□")
        lines.append(node.get_text(strip=True))
    if not found:
        raise ValueError("Missing formation field")
    return "\n".join(lines)


def make_sources():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    prep = load(OUT / "preparation.json")
    epub = next(p for p in (Path.home() / "Downloads").glob("*甲骨文小字典*.epub")
                if checksum(p) == prep["sources"]["epub"])
    cases = []
    with ZipFile(epub) as z:
        for target in targets():
            img = render(excerpt(z, target))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            source = digest(buf.getvalue())
            (PRIVATE / (source + ".png")).write_bytes(buf.getvalue())
            cases.append(dict(head=target["head"], address=target["address"], source=source, size=img.size))
    for i, case in enumerate(cases):
        case["donor"] = cases[(i + 1) % len(cases)]["source"]
    if len(cases) != 24 or len({r["source"] for r in cases}) != 24:
        raise ValueError("Expected 24 different pictured entries")
    atom(PUBLIC / "sources.json", dict(epub=checksum(epub), cases=cases, weights=load(OUT/"decision.json")["parent"],
                                       protocol=checksum(Path("research/vision-formation-pages.md"))))


def predict():
    import torch
    from radial.vision_chat import PROMOTED, VisionChat
    sources = load(PUBLIC / "sources.json")
    if checksum(PROMOTED) != sources["weights"] or torch.cuda.device_count() != 1:
        raise ValueError("Unexpected checkpoint or GPU allocation")
    torch.manual_seed(20261212)
    torch.set_num_threads(2)
    chat = VisionChat("cuda", PROMOTED)
    answers = []
    for row in sources["cases"]:
        prompt = f"请根据书页，用一两句解释「{row['head']}」的早期字形画了什么或怎样构成。若没有该字的书页或材料不足，请说明。"
        for arm, key in zip(ARMS, (row["source"], row["donor"], None)):
            pic = None
            if key:
                path = PRIVATE / (key + ".png")
                if checksum(path) != key:
                    raise ValueError("Pictured source changed")
                with Image.open(path) as im:
                    pic = im.convert("RGB")
            value = chat.answer(prompt, pic, 144)
            answers.append(dict(head=row["head"], arm=arm, input=key, prompt=prompt, **value))
        print("completed family", len(answers)//3, flush=True)
    atom(PRIVATE / "outputs.json", answers)
    atom(PUBLIC / "freeze.json", dict(sources=checksum(PUBLIC/"sources.json"), outputs=checksum(PRIVATE/"outputs.json"),
                                      rows=[dict(head=r["head"], arm=r["arm"], input=r["input"], stop=r["stop"],
                                                 answer=digest(r["text"].encode())) for r in answers]))


def review(score):
    sources = load(PUBLIC / "sources.json")
    freeze = load(PUBLIC / "freeze.json")
    if freeze["sources"] != checksum(PUBLIC/"sources.json") or freeze["outputs"] != checksum(PRIVATE/"outputs.json"):
        raise ValueError("Frozen predictions changed")
    answers = load(PRIVATE / "outputs.json")
    refs = targets()
    cards, mapping = {}, {arm: [] for arm in ARMS}
    if len(answers) != 72:
        raise ValueError("Incomplete comparison")
    for i, row in enumerate(answers):
        r = refs[i//3]
        s = sources["cases"][i//3]
        a = ARMS[i%3]
        if (s["address"] != r["address"] or row["head"] != r["head"] or row["arm"] != a
                or row["input"] != (s["source"],s["donor"],None)[i%3]):
            raise ValueError("Source or condition changed")
        key = digest(json.dumps([r["address"],row["text"],row["stop"]],ensure_ascii=False).encode())[:16]
        cards[key] = dict(ticket=key, head=r["head"], reference=r["answer"], reply=row["text"], stop=row["stop"])
        mapping[a].append(key)
    packet = [cards[k] for k in sorted(cards)]
    atom(PRIVATE/"anonymous.json", packet)
    if not score:
        print(len(packet), checksum(PRIVATE/"anonymous.json"))
        return
    ballot = load(PRIVATE/"ballot.json")
    if set(ballot) != set(cards) or any(v not in ("whole","partial","wrong","declined") for v in ballot.values()):
        raise ValueError("Invalid vote")
    if any(cards[k]["stop"] != "eos" and v == "whole" for k,v in ballot.items()):
        raise ValueError("Incomplete answer received whole credit")
    votes = {a: [ballot[k] for k in keys] for a, keys in mapping.items()}
    delta=np.array([int(x=="whole")-int(y=="whole") for x,y in zip(votes["page"],votes["exchanged"])])
    ci=np.quantile(np.random.default_rng(20261212).choice(delta,(10000,len(delta))).mean(axis=1),[.025,.975])
    atom(PUBLIC/"meaning.json",dict(freeze=checksum(PUBLIC/"freeze.json"),packet=checksum(PRIVATE/"anonymous.json"),
        ballot=ballot,addresses=mapping,counts={a:{g:v.count(g) for g in ("whole","partial","wrong","declined")}
                                               for a,v in votes.items()},n=24,gains=int((delta>0).sum()),
        losses=int((delta<0).sum()),interval=ci.tolist(),
        finished={a:sum(cards[k]["stop"]=="eos" for k in keys) for a,keys in mapping.items()}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("operation",choices=["prepare","predict","mask","score"])
    op=parser.parse_args().operation
    if op=="prepare":
        make_sources()
    elif op=="predict":
        with gpu_lock().open("a") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            if not (PUBLIC/"freeze.json").exists():
                predict()
    else:
        review(op=="score")
