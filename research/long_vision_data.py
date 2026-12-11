"""Build the resumable visual instruction mixture using locally addressed corpora."""
import hashlib
import json
import math
import os
import sqlite3
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from research.vision_paths import raw_root

WORK = Path(".local/multimodal")
RUN = WORK / "long-vision-v1"
DB = RUN / "sources.sqlite3"
SEED = 20261211
# Sixteen consecutive examples span every domain; translations vary direction and form.
CYCLE = ("translation", "formation", "dialogue", "translation", "charts", "cmrc", "translation", "books",
         "formation", "dialogue", "translation", "science", "cmrc", "dialogue", "translation", "formation")


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def key(text):
    return digest(" ".join(text.casefold().split()))


def checksum(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2 ** 20), b""):
            h.update(chunk)
        return h.hexdigest()


def json_out(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def build():
    RUN.mkdir(parents=True, exist_ok=True)
    if DB.exists():
        raise FileExistsError(DB)
    scratch = DB.with_suffix(".building")
    if scratch.exists():
        scratch.unlink()
    db = sqlite3.connect(scratch)
    db.execute("create table samples(domain text, idx integer, payload text, primary key(domain,idx)) without rowid")
    counts = Counter()
    raw = raw_root()
    assets = {}

    def pinned(path):
        assets[str(path)] = checksum(path)
        return path

    def add(domain, row):
        db.execute("insert into samples values(?,?,?)", (domain, counts[domain], json.dumps(row, ensure_ascii=False)))
        counts[domain] += 1

    def opus(split):
        path = pinned(raw / "opus100-en-zh" / (split + ".parquet"))
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            for item in batch.to_pylist():
                tr = item["translation"]
                yield tr["en"].strip(), tr["zh"].strip()

    blocked_en, blocked_zh = set(), set()
    for split in ("validation", "test"):
        for en, zh in opus(split):
            blocked_en.add(key(en))
            blocked_zh.add(key(zh))
    seen = set()
    for en, zh in opus("train"):
        if not (8 <= len(en) <= 320 and 2 <= len(zh) <= 180 and any("一" <= c <= "鿿" for c in zh)):
            continue
        a, b = key(en), key(zh)
        if a in blocked_en or b in blocked_zh or (a, b) in seen:
            continue
        seen.add((a, b))
        add("translation", {"en": en, "zh": zh})
    del seen
    blocked = set()
    dev = []
    for split in ("validation", "test"):
        rows = [json.loads(s) for s in pinned(WORK / (split + ".jsonl")).read_text().splitlines()]
        blocked.update(r["group"] for r in rows)
        if split == "validation":
            for task in ("translation", "chart", "science", "dialogue_zh", "dialogue_en"):
                dev.extend(r for r in rows if r["task"] == task)
    for s in pinned(WORK / "train.jsonl").read_text().splitlines():
        r = json.loads(s)
        if r["task"] in ("chart", "science") and r["group"] not in blocked:
            add({"chart": "charts", "science": "science", "dialogue_en": "dialogue"}[r["task"]], r)
    for item in json.loads(pinned(raw / "alpaca_zh.json").read_bytes()):
        prompt = (item["instruction"] + "\n" + item["input"]).strip()
        answer = item["output"].strip()
        if key(prompt) not in blocked and 2 <= len(prompt) <= 1000 and 1 <= len(answer) <= 680:
            add("dialogue", {"prompt": prompt, "answer": answer})
    for s in pinned(raw / "databricks_dolly_15k/databricks-dolly-15k.jsonl").read_text().splitlines():
        item = json.loads(s)
        prompt = (item["instruction"] + "\n" + item["context"]).strip()
        answer = item["response"].strip()
        if key(prompt) not in blocked and 2 <= len(prompt) <= 1000 and 1 <= len(answer) <= 680:
            add("dialogue", {"prompt": prompt, "answer": answer})
    formation = WORK / "historical-glyph/natural-formation"
    formation_rows = json.loads(pinned(formation / "train.json").read_bytes())
    reserved_heads = set(sorted({r["head"] for r in formation_rows}, key=lambda h: digest("retention/" + h))[:32])
    for r in formation_rows:
        if r["head"] in reserved_heads:
            if not any(d.get("task") == "formation" and d["group"] == r["head"] for d in dev):
                dev.append(dict(r, task="formation", group=r["head"]))
        else:
            add("formation", r)
    held_passages = {key(para["context"]) for doc in json.loads((raw / "cmrc2018/cmrc2018_dev.json").read_bytes())["data"]
                     for para in doc["paragraphs"]}
    for split in ("train", "dev"):
        records = json.loads(pinned(raw / "cmrc2018" / f"cmrc2018_{split}.json").read_bytes())
        for doc in records["data"]:
            for para in doc["paragraphs"]:
                passage = para["context"]
                if not 8 <= len(passage) <= 820 or (split == "train" and key(passage) in held_passages):
                    continue
                for qa in para["qas"]:
                    if not qa["answers"]:
                        continue
                    r = dict(prompt=qa["question"] + "\n根据原文简短回答。", answer=qa["answers"][0]["text"],
                             passage=passage, group=key(passage), task="cmrc")
                    if split == "train":
                        add("cmrc", r)
                    elif len([1 for d in dev if d["task"] == "cmrc"]) < 32 and all(
                            d.get("group") != r["group"] for d in dev):
                        dev.append(r)
    for path in sorted((raw / "pg19-optical/train").glob("*.txt")):
        paragraphs = [" ".join(p.split()) for p in pinned(path).read_text(errors="replace").split("\n\n")]
        for first, second in zip(paragraphs[5:-6], paragraphs[6:-5]):
            if 60 <= len(first) <= 450 and 35 <= len(second) <= 440:
                add("books", dict(prompt="Continue with the next paragraph of this book.", passage=first,
                                  answer=second, book=path.stem))
    if any(not counts[d] for d in CYCLE):
        raise RuntimeError(counts)
    db.commit()
    db.close()
    os.replace(scratch, DB)
    panel = []
    for task in sorted({r["task"] for r in dev}):
        ranked = sorted((r for r in dev if r["task"] == task), key=lambda r: digest("long-v1/" + str(r["group"])))
        panel.extend(ranked[:12])
    json_out(RUN / "development.json", panel)
    json_out(RUN / "data.json", dict(counts=counts, assets=assets, database=checksum(DB),
                                    development=checksum(RUN / "development.json"), cycle=CYCLE, seed=SEED))


class Stream:
    def __init__(self):
        self.db = sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True)
        manifest = json.loads((RUN / "data.json").read_text())
        self.counts = manifest["counts"]
        self.strides = {}
        for domain, n in self.counts.items():
            stride = int(digest(str(SEED) + domain)[:12], 16) % n or 1
            while math.gcd(stride, n) != 1:
                stride += 1
            self.strides[domain] = stride

    def get(self, index):
        lap, j = divmod(index, len(CYCLE))
        boundary = 4000
        late = ("translation", "formation", "dialogue", "translation", "translation", "cmrc", "translation", "books",
                "translation", "dialogue", "translation", "science", "charts", "books", "translation", "translation")
        cycle = CYCLE if lap < boundary else late
        domain = cycle[j]
        visit = min(lap, boundary) * CYCLE.count(domain) + max(0, lap-boundary)*late.count(domain) + cycle[:j].count(domain)
        n = self.counts[domain]
        epoch, loc = divmod(visit, n)
        idx = (int(digest(f"{SEED}/{domain}/{epoch}")[:12], 16) + self.strides[domain] * loc) % n
        row = json.loads(self.db.execute("select payload from samples where domain=? and idx=?", (domain, idx)).fetchone()[0])
        if domain == "translation":
            direction = (visit + epoch) % 2
            lang, target = (("en", "zh"), ("zh", "en"))[direction]
            question = ("请翻译成中文。", "Translate into English.")[direction]
            pictured = (visit // 2 + epoch) % 2 == 0
            row = {"prompt": question if pictured else question + "\n" + row[lang],
                   "passage": row[lang] if pictured else None, "answer": row[target]}
        return row, domain


def image(row):
    if row.get("passage"):
        from research.vision_printed_language import render
        return render(row["passage"])
    path = row.get("path") or (WORK / "images" / row["image"] if row.get("image") else None)
    if path:
        with Image.open(path) as pic:
            return pic.convert("RGB")
    return None


if __name__ == "__main__":
    build()
