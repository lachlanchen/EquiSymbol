"""Build the paired-view trial from addressed book entries and the production desk."""
import base64
import gzip
import hashlib
import io
import json
import random
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from opencc import OpenCC
from playwright.sync_api import sync_playwright

from research.chat_assets import checksum
from research.historical_bilingual import FOLDER, PUBLIC, read
from research.vision_data import atom
from research.vision_formation_pages import excerpt
from research.vision_paths import ilm_root
from research.vision_printed_language import render
from research.vision_reference_books import LOCAL, OUT, epub_rows

DATA = FOLDER.parent / "formation-views"
REPORT = PUBLIC / "formation-views"
WEIGHT = Path("models/vision-chat/controls/formation-views.safetensors")
LABELS = ["甲骨文", "金文", "春秋文字", "战国文字", "篆书", "隶书"]
QUESTION = "请根据图片中的《说文》解释构形，指出表义和表音的构件，或说明象什么形。若没有释文请说明。再列出图中收录的字形类别。"
FAMILY = OpenCC("t2s").convert


def rank(value):
    return hashlib.sha256(("formation-views-v1/" + value).encode()).hexdigest()


def store(png):
    path = DATA / (hashlib.sha256(png).hexdigest() + ".png")
    if not path.exists():
        path.write_bytes(png)
    return str(path)


def picture(text):
    buf = io.BytesIO()
    render(text).save(buf, format="PNG")
    return store(buf.getvalue())


def edition(row):
    pair = re.search(r"[从從](.)[，、]?(.)聲[。；]", row["text"])
    if pair and pair[1] != pair[2] and pair[1] in row.get("semantic", []) and pair[2] in row.get("phonetic", []):
        return dict(kind="compound", semantic=pair[1], phonetic=pair[2])
    shape = re.search(r"(象[^。；，：]{2,20}形)[。；]", row["text"])
    if shape and not row.get("phonetic"):
        return dict(kind="depiction", shape=shape[1])
    return None


def build():
    DATA.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    if (REPORT / "reservation.json").exists():
        raise FileExistsError("Roster sealed")
    src = ilm_root() / "datasets/ilm_etym/zh"
    desk = {k: d for f in sorted(Path("docs/glyphs/sources").glob("*.json")) for k, d in read(f).items()}
    old = read(FOLDER / "rows.json")
    book = LOCAL / "queue/reference-books.jsonl"
    book_receipt = read(OUT / "preparation.json")
    if checksum(book) != book_receipt["train"]["sha256"]:
        raise ValueError("Book roster changed")
    previous = [json.loads(line) for line in book.read_text().splitlines()]
    kyoto = {FAMILY(r["answer"].split("。")[0]) for r in previous if r["source"] == "seal"}
    blocked = {FAMILY(r["head"]) for r in old}
    historical_hold = {FAMILY(r["head"]) for name in ("reading", "dual") for r in read(PUBLIC / (name+"-sources.json"))["cases"]}
    protected = historical_hold | {FAMILY(r["head"]) for r in old if r["split"] == "test"}
    for name in ("reference-books/formation-test.jsonl", "intake/reference-books.held.jsonl"):
        for line in (LOCAL / name).read_text().splitlines():
            r = json.loads(line)
            protected.update(FAMILY(c) for c in re.findall(r"「(.)」", r["prompt"]))
            if r.get("image"):
                protected.add(FAMILY(r["answer"].split("。")[0]))
    blocked |= protected
    eligible = {}
    for line in gzip.open(src / "shuowen.jsonl.gz", "rt"):
        r = json.loads(line)
        c = r["char"]
        d = desk.get(c)
        target = edition(r)
        if not target or not d or not d["forms"] or not d.get("shuowen") or d["shuowen"][0][2] != r["text"] or len(r["text"]) > 150:
            continue
        labels = [LABELS[int(i)] for i in sorted(d["forms"])]
        eligible.setdefault(FAMILY(c), dict(head=c, xu_id=r["id"], quote=r["text"], labels=labels, **target))
    test = []
    train = []
    for kind, n in [("compound", 32), ("depiction", 12)]:
        families = sorted((g for g, r in eligible.items() if r["kind"] == kind and g not in protected), key=rank)
        selected = [g for g in families if g not in blocked and desk[eligible[g]["head"]]["fit"] is None][:n]
        test.extend(selected)
        train.extend([g for g in families if g not in selected][:1024])
    held = set(test) | protected
    if len(test) < 33 or held.intersection(train):
        raise ValueError("Insufficient or overlapping families")
    entries = []
    probes = []
    with sync_playwright() as p:
        tab = p.chromium.connect_over_cdp("http://127.0.0.1:9478").contexts[0].new_page()
        try:
            tab.goto("http://127.0.0.1:8182/glyphs/")
            tab.locator("#study").wait_for()
            for i, g in enumerate(test + train):
                r = eligible[g]
                c = r["head"]
                d = desk[c]
                paths = {}
                for view in ["full", "focused", "missing"]:
                    if view == "focused" and g in test or view == "missing" and g not in test and i % 3:
                        continue
                    data = dict(d)
                    if view != "full":
                        data.update(origin="", definition="")
                    if view == "missing":
                        data["shuowen"] = []
                    encoded = tab.evaluate("""async ([head,data])=>{
                        const {page}=await import('./desk.mjs');
                        const ink=Uint8Array.from(atob(data.ink),c=>c.charCodeAt(0));
                        return page({head,data,ink}).toDataURL().split(',')[1]}""", [c, data])
                    paths[view] = store(base64.b64decode(encoded, validate=True))
                if g in test:
                    probes.append(dict(**r, **paths, prior_kyoto=g in kyoto))
                    continue
                formation = (f"「{r['semantic']}」表义，「{r['phonetic']}」表音。" if r["kind"] == "compound" else r["shape"] + "。")
                for view, path in paths.items():
                    description = formation if view != "missing" else "图中没有《说文》释文，无法据此确定构形。"
                    entries.append(dict(head=c, source="desk-"+view, path=path, prompt=QUESTION,
                                        answer=description+"图中收录："+ "、".join(r["labels"])+"。"))
        finally:
            tab.close()
    for r in old:
        if r["split"] == "train" and FAMILY(r["head"]) not in held:
            entries.append(dict(head=r["head"], source="bilingual", path=str(FOLDER/(r["image"]+".png")), prompt=r["prompt"], answer=r["answer"]))
    epub = Path.home()/"Downloads/甲骨文小字典.epub"
    if checksum(epub) != book_receipt["sources"]["epub"]:
        raise ValueError("EPUB changed")
    edition_rows = {(r["head"], r["answer"]):r for r in epub_rows(epub)}
    with ZipFile(epub) as archive:
        for r in previous:
            if r["source"] != "formation":
                continue
            head = re.search("「(.)」", r["prompt"])[1]
            match = edition_rows[head, r["answer"]]
            if any(FAMILY(c) in held for c in match["aliases"]):
                continue
            entries.append(dict(source="Ochiai", head=head, path=picture(excerpt(archive, match)), prompt=r["prompt"], answer=r["answer"][:240]))
    seals = [r for r in previous if r["source"] == "seal" and FAMILY(r["answer"].split("。")[0]) not in held]
    for r in sorted(seals, key=lambda r: rank(r["image"]))[:128]:
        path=FOLDER.parent.parent / "images" / r["image"]
        if checksum(path) != r["image"]:
            raise ValueError("Kyoto photograph changed")
        entries.append(dict(source="Kyoto", head=r["answer"].split("。")[0], path=str(path), prompt=r["prompt"], answer=r["answer"]))
    notes = [json.loads(x) for x in gzip.open(src/"shuowen_duan_notes.jsonl.gz","rt")]
    count = 0
    for r in sorted(notes,key=lambda r:rank(str(r["id"]))):
        if FAMILY(r["char"]) not in set(train):
            continue
        n = next((n for n in r["notes"] if 4 <= len(n["note"]) <= 60 and 2 <= len(n["text"]) <= 50),None)
        if not n:
            continue
        entries.append(dict(source="Duan", head=r["char"], path=picture(r["char"]+"　段玉裁注\n"+n["text"]+"\n"+n["note"]),
                            prompt="请照图片抄录段玉裁对此句的注。",answer=n["note"]))
        count += 1
        if count == 128:
            break
    random.Random(61211).shuffle(entries)
    if {FAMILY(r["head"]) for r in entries} & held:
        raise ValueError("Head leaked into training")
    atom(DATA/"train.json",entries)
    atom(DATA/"test.json",probes)
    atom(REPORT/"reservation.json",dict(protocol=checksum(Path("research/formation-views.md")),
        train=checksum(DATA/"train.json"),test=checksum(DATA/"test.json"),sources=dict(Counter(r["source"] for r in entries)),
        families=len({FAMILY(r["head"]) for r in entries}), cases=[dict(head=r["head"],kind=r["kind"],full=Path(r["full"]).stem,missing=Path(r["missing"]).stem,prior_kyoto=r["prior_kyoto"]) for r in probes],
        edition_files={f:checksum(src/f) for f in ("shuowen.jsonl.gz","shuowen_duan_notes.jsonl.gz")},epub=checksum(epub)))
    print(len(probes),Counter(r["source"] for r in entries),flush=True)


if __name__ == "__main__":
    build()
