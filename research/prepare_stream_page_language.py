"""Materialize a source-only set of bilingual requests for a fixed local language partner."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from radial.stream_visual_slots import PIN as ASSETS
from radial.stream_visual_slots import REV
from research import read_stream_flow as flow
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows

old = flow.old
parallel = old.inputs.parallel
print_source = old.inputs.paper.sources
HERE = "research/prepare_stream_page_language.py"
ROOT = flow.base.DEVICE / "language"
OUT = flow.base.PUBLIC / "language"
BRIEF = OUT / "design.md"
CARD = OUT / "inputs.json"
QUESTIONS = ROOT / "questions.jsonl.gz"
PHOTOS = print_source.PAGES / "images.zip"
PREVIOUS = old.inputs.PUBLIC / "verification.json"
PLAN = "675bcc31c6408a56471b14e7fdad30f04d79b3927d124a41eb8b0912a6f7caf9"
EARLIER = "11d8529bb5b3f2bd559bb743c58a39ed8657cfcba88e4cb25682c44339abd582"
RECOUNT = "d917be8e169005c95205acf22fc61e091d1bd04e6bd853b5793f3ff7330bc75c"
PAGES = "ac66299cf38a8fe6da28b1fda676238f70c3c24711225239099d62f90ca601bf"
TRANSFER = "75f39daf0aff4fe45ad91c0a86e90691dbf730ecf24fa77c164d208df3bb004f"
TASKS = ("read", "translate")
TEXT = ("typed", "field", "swapped", "omitted")
PAGE = ("learned", "camera", "photo", "combined")
ALL = (*TEXT, "both", *(edition + "-" + kind for edition in flow.STYLES for kind in PAGE))


def signature():
    if not __debug__:
        raise RuntimeError("Need assertion checking")
    assert (
        sha(BRIEF) == PLAN
        and sha(flow.OUT) == PAGES
        and sha(flow.base.PUBLIC / "recount.json") == RECOUNT
    )
    assert sha(PREVIOUS) == EARLIER and read(PREVIOUS)["freeze"] == TRANSFER == sha(old.FROZEN)
    assert sha(print_source.DOC) == old.inputs.NEWS
    assert sha(PHOTOS) == read(print_source.DOC)["files"]["images.zip"]
    return dict(
        protocol=PLAN,
        continuous=PAGES,
        proof=RECOUNT,
        separated=TRANSFER,
        earlier=EARLIER,
        partner=ASSETS,
        revision=REV,
        photos=sha(PHOTOS),
        bindings={
            str(p): sha(p)
            for p in [
                HERE,
                flow.HERE,
                old.HERE,
                old.inputs.HERE,
                Path(parallel.__file__).relative_to(Path.cwd()),
            ]
        },
    )


def digest(b):
    return sha256(b).hexdigest()


def key(task, text, photo):
    if task not in TASKS or not text.strip() or "\0" in text:
        raise ValueError("Expected framed content")
    if photo is not None and (task != "read" or len(photo) != 64 or bytes.fromhex(photo).hex() != photo):
        raise ValueError("Expected a reading image")
    return digest(
        b"es/visible-page/1\0"
        + task.encode()
        + b"\0"
        + str(old.CAP[task]).encode()
        + b"\0"
        + (photo or "-").encode()
        + b"\0"
        + text.encode()
    )


def cases(articles, letters, versions, chosen):
    by_id = {v["id"]: v for v in articles}
    for v in articles:
        task = v["task"]
        for j in range(len(v["prompts"])):
            for arm in ALL if task == "read" else TEXT:
                photo = None
                if "-" not in arm:
                    text = old.query(by_id, letters, arm, chosen, v, j)
                else:
                    style, kind = arm.split("-")
                    r = versions[v["id"], style]
                    orig = v["camera"][style]
                    assert r["photo"] == orig["original"] and r["file"] == orig["file"]
                    assert r["versions"]["camera-line"] == orig["transcript"]
                    if kind in ("photo", "combined"):
                        photo = r["photo"]
                    context = (
                        ""
                        if kind == "photo"
                        else r["versions"][("camera" if kind == "camera" else "learned") + "-line"]
                    )
                    text = parallel.reading(context, v["questions"][j], v["lang"])
                yield dict(
                    id=v["id"],
                    number=j,
                    arm=arm,
                    lang=v["lang"],
                    task=task,
                    image=photo,
                    text=text,
                    key=key(task, text, photo),
                )


def prior():
    _, asked, logs = flow.verify(PAGES)
    info, articles, requests, _, readings = old.verify(TRANSFER)
    assert info["selected"] == "field"
    letters = {(r["model"], r["address"]): r for r in readings}
    subset = logs["boundaries"][: len(asked)]
    for a, b in zip(asked, subset, strict=True):
        assert (a["photo"], a["key"], a["style"]) == (b["photo"], b["id"], b["style"])
    pages = {(r["id"], r["style"]): r for r in subset}
    assert len(pages) == 344
    work = list(cases(articles, letters, pages, info["selected"]))
    # A change to the framing, a substituted spelling, or loss of the question
    # would change the earlier native prompt. No label is needed for this check.
    earlier = {(r["id"], r["number"], r["arm"]): r for r in requests + logs["requests"]}
    codec, _ = old.lexicon()
    checked = 0
    for w in work:
        arm = w["arm"]
        if w["image"] is not None:
            continue
        native = arm if "-" not in arm else arm + "-line"
        r = earlier[w["id"], w["number"], native]
        prompt, lost = parallel.chat_ids(w["text"], codec, "native", old.CAP[w["task"]])
        assert r["lost"] == lost and flow.identity(prompt) == r["answer"]
        checked += 1
    assert checked == 4120
    return work


def consolidate(rows):
    by = {}
    counts = Counter()
    keys = set()
    for w in rows:
        k = w["key"]
        task = w["task"]
        assert k == key(task, w["text"], w["image"])
        identity = (w["id"], w["number"], w["arm"])
        assert identity not in keys and w["arm"] in (ALL if task == "read" else TEXT)
        keys.add(identity)
        v = dict(task=task, key=k, text=w["text"], image=w["image"])
        assert by.setdefault(k, v) == v
        counts[task] += 1
    assert counts == {"read": 4472, "translate": 1024} and len(keys) == 5496
    assert len({r["image"] for r in rows if r["image"]}) == 344
    assert sum(r["image"] is not None for r in rows) == 1376
    return list(by.values())


def verify(pin):
    if not pin or sha(CARD) != pin:
        raise ValueError("External inputs receipt required")
    meta = read(CARD)
    assert meta["sources"] == signature()
    work = list(load_rows(QUESTIONS, meta["questions"]))
    distinct = consolidate(work)
    assert len(distinct) == meta["physical"]
    return meta, work, distinct


def run(plan, older, newer):
    t = perf_counter()
    unit = cpu()
    if CARD.exists() or QUESTIONS.exists() or (plan, older, newer) != (PLAN, EARLIER, RECOUNT):
        raise ValueError("Expected pre-registered checks and a fresh directory")
    sig = signature()
    work = prior()
    distinct = consolidate(work)
    photos = {w["image"] for w in distinct if w["image"]}
    with ZipFile(PHOTOS) as z:
        assert set(z.namelist()) == photos
        for p in photos:
            assert digest(z.read(p)) == p
    assert signature() == sig
    saved = save_rows(QUESTIONS, work)
    assert list(load_rows(QUESTIONS, saved)) == work
    report = dict(
        sources=sig,
        questions=saved,
        logical=len(work),
        physical=len(distinct),
        images=len(photos),
        units=dict(Counter(w["task"] + "-" + w["lang"] for w in work if w["arm"] == "typed")),
        groups=dict(Counter("photograph" if w["image"] else w["task"] for w in distinct)),
        cost=receipt(unit, t),
    )
    write(CARD, report)
    print(sha(CARD), report["physical"], report["groups"], report["cost"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
