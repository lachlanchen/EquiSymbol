"""Freeze literal subjects on the two question-only rosters, then consult the designated shelf once."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
import torch

from research.stream_runtime import job
from radial.stream_subject import Reader, LEXICAL, identified, record, decode
from radial.stream_edition import bind_page
from research import emit_stream_visual_selection as former
from research import emit_stream_order as section
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows

qs, docs = section.qs, section.docs
PUB = qs.PUB.parent / "address"
PRIVATE = qs.PRIVATE.parent / "address"
PLAN = "04b5ca0bf5d5d3fbc000d8883860e1595925dc0a380ba0da756ca446ec136467"
Q = "5674f9d35a1a7e20a4b565178e6569954d0c11be8747c8ef9632371affe59829"
EARLIER = "98b79fc57419c7cc3a6f81f14d4a0a54adde1324d1eecad11dd923ab5fdaf1fc"
REGISTER = PUB / "locations.json"
ASSETS = PRIVATE / "consult"
SEED = 125389


def pins():
    if sha(PUB / "design.md") != PLAN or sha(qs.QUESTIONS) != Q or sha(former.FREEZE) != EARLIER:
        raise ValueError("Unregistered subjects")
    old = read(former.FREEZE)
    assert old["fits"]["lexical"] == LEXICAL
    assert old["bindings"] == former.signatures()
    return dict(
        design=PLAN,
        questions=Q,
        past=EARLIER,
        locator=LEXICAL,
        bindings=former.signatures()
        | {
            k: sha(k)
            for k in (
                "radial/stream_subject.py",
                "research/locate_stream_titles.py",
                "research/emit_stream_order.py",
                "research/stream_order_questions.py",
                "research/stream_excerpt_sources.py",
                "radial/stream_edition.py",
                "radial/stream_shelf.py",
                "research/stream_shelf.py",
            )
        },
    )


def source():
    calls = qs.cases(Q)[0]

    def project(i, r):
        code = r["set"]
        if code not in ("order", "history", "alternate", "dev", "test"):
            raise ValueError("Missing shelf split")
        # The release chooses the library and the response budget, never the locator.
        lib = code if code in ("dev", "test") else "fit"
        assert i == r["index"]
        return dict(index=i, packet=r["packet"], set=code, library=lib)

    return [project(j, r) for j, r in enumerate(calls)]


def packet(joint, r):
    root = qs.FOLDER if r["index"] >= qs.OLD else docs.FOLDER
    cells = docs.reopen(joint, root, r["packet"])
    return identified(joint, cells)


def earlier(rows):
    prior = read(former.FREEZE)
    name = "readings.jsonl.gz"
    selected = list(load_rows(former.ROOT / name, prior["files"][name]))[-qs.OLD :]
    assert len(selected) == qs.OLD
    same = 0
    for j, (left, right) in enumerate(zip(rows[: qs.OLD], selected, strict=True)):
        assert left["packet"] == right["question"]
        old = right["arms"]["lexical"]
        same += int(
            all(
                old[k] == left["selection"][k]
                for k in ("code", "sha256", "surface", "left", "right", "source")
            )
        )
    return same


def paths(folder):
    return {p.name: sha(p) for p in sorted(folder.iterdir())}


def records(pin):
    if not pin or sha(REGISTER) != pin:
        raise ValueError("Supply the subject release")
    meta = read(REGISTER)
    assert all(meta[k] == v for k, v in pins().items())
    assert paths(ASSETS) == meta["files"]
    visits = list(load_rows(ASSETS / "visits.jsonl.gz", meta["files"]["visits.jsonl.gz"]))
    pages = read(ASSETS / "pages.json")
    calls = source()
    assert all(
        all(v[k] == val for k, val in c.items())
        and v["view"] == "consult"
        and 0 <= v["article"] < len(pages)
        for v, c in zip(visits, calls, strict=True)
    )
    assert earlier(visits) == meta["earlier_equal"]
    return meta, visits, pages


@torch.inference_mode()
def choose(plan):
    start = perf_counter()
    assert __debug__ and PLAN == plan and not REGISTER.exists() and not ASSETS.exists()
    fixed = pins()
    calls = source()
    assert len(calls) == qs.OLD + qs.NEW
    PRIVATE.mkdir(exist_ok=True)
    assert torch.cuda.device_count() == 1
    with job(0.72) as runner, TemporaryDirectory(dir=PRIVATE) as tmp:
        assert "4090" in torch.cuda.get_device_name()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        tick = perf_counter()
        reader = Reader.load("lexical", LEXICAL, device=runner.device)
        joint = reader.joint
        folder = Path(tmp)
        torch.cuda.synchronize()
        setup = perf_counter() - tick
        tick = perf_counter()
        values = [packet(joint, q) for q in calls]
        restored = perf_counter() - tick
        tick = perf_counter()
        decisions = []
        # Fixed sequential groups without a title, a reference page or a library identifier.
        for j in range(0, len(calls), 64):
            group = [(q, None) for q in values[j : j + 64]]
            decisions.extend(record(x) for x in reader.many(group))
        torch.cuda.synchronize()
        inference = perf_counter() - tick
        tick = perf_counter()
        visits, documents, cache = [], [], {}
        stack, shelves = docs.openbooks()
        with stack:
            for c, s, decision in zip(calls, values, decisions, strict=True):
                selection = decode(joint, s, decision)
                shelf = shelves[c["library"]]
                word = selection.project()
                page = shelf.lookup(word)
                token = (c["library"], word)
                if token not in cache:
                    desc, line = docs.picture(joint, shelf, page, folder)
                    cache[token] = (len(documents), line)
                    documents.append(desc)
                n, line = cache[token]
                assert documents[n]["record"] == (section.h(page.text()) if page else None)
                bound = bind_page(joint.alphabet.encode, s.project(), line)
                visits.append(
                    dict(**c, selection=decision, article=n, prompt=bound.prompt, view="consult")
                )
        consult = perf_counter() - tick
        same = earlier(visits)
        save_rows(folder / "visits.jsonl.gz", visits)
        write(folder / "pages.json", documents)
        files = paths(folder)
        assert fixed == pins()
        report = dict(
            **fixed,
            files=files,
            calls=len(calls),
            earlier_equal=same,
            old=qs.OLD,
            new=qs.NEW,
            distinct_lookups=len(documents),
            shelves=dict(Counter(r["library"] for r in calls)),
            setup=setup,
            restore=restored,
            inference=inference,
            consult=consult,
            cost=section.initial.bound(start),
        )
        folder.rename(ASSETS)
    write(REGISTER, report)
    print(sha(REGISTER), len(calls), same, report["cost"], flush=True)


if __name__ == "__main__":
    choose(*sys.argv[1:])
