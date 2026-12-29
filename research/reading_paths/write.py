"""Freeze the original visible answer for every requested book lookup."""

from time import perf_counter
from zipfile import ZipFile
import sys
import torch
from equisymbol.document_eye import session, paths
from research.reading_library import desk
from research.reading_shelf import native, study as v
from research.document_eye import package
from research.document_eye.study import s
from . import study as p, rank, questions
from .study import b, c, ed

STAGE = "write"
INK = "answers.zip"
LEDGER = "requests.gz"
ARMS = (
    "chain",
    "full",
    "bigram",
    "specified",
    "other",
    "any",
    "picture",
    "typed",
    "joint_picture",
    "joint_typed",
)
COMPANION = (
    "equisymbol/language.py",
    "equisymbol/reading_recipes.py",
    "equisymbol/visual_dialogue/surface.py",
    "equisymbol/visual_dialogue/sightline.py",
    "equisymbol/visual_dialogue/reading_field.py",
    p.S / "session.py",
    p.S / "companion.py",
    p.S / "alignment.py",
    p.S / "glance.py",
    b.R / "desk.py",
    b.R / "write.py",
    "research/reading_glance/seal.py",
)
SHARED = (
    p.R / "write.py",
    p.R / "rank.py",
    p.path("rank"),
    p.path("parity"),
    p.path("vectors"),
    p.path("questions"),
    p.path("roster"),
    p.R / "questions.py",
    p.R / "encode.py",
    v.R / "native.py",
    p.S / "shelf.py",
    p.S / "paths.py",
    p.S / "library.py",
    p.S / "volume_store.py",
    b.path("books"),
    b.path("questions"),
    b.path("editions"),
    b.R / "whole.py",
)


def addresses(frames, results, starts):
    for i, record in enumerate(frames):
        k = record["edition"]
        assert i == record["ordinal"] and ed.ALL[i // 8] == k
        lo, hi = starts[k]
        other = frames[i // 8 * 8 + (i + 1) % 8]
        assert other["edition"] == k and record["page"] != other["page"]
        j = i + 456
        indices = {}
        for name in ARMS:
            if name == "specified":
                pos = lo + record["page"] - 1
            elif name == "other":
                pos = lo + other["page"] - 1
            elif name == "any":
                pos = int(
                    paths.order(results["global"][j, p.METHODS.index("chain")])[0]
                )
            else:
                arr = results["within"][j, p.METHODS.index(name), : hi - lo]
                pos = lo + int(paths.order(arr)[0])
            assert 0 <= pos < 5657
            if name != "any":
                assert lo <= pos < hi
            indices[name] = int(pos)
        yield indices


def inputs(pin):
    check = p.read("parity", pin)
    frozen = p.read("rank", check["rank"])
    assert frozen["modes"] == list(p.METHODS)
    ranks = p.arrays(frozen, rank.DATA)
    task = p.read("questions", frozen["questions"])
    roster = p.read("roster", task["roster"])
    cues = p.rows(task, questions.ASK)
    ledger = p.rows(frozen, rank.VOTES)[512 + 456 : 512 + 456 + 72]
    index = list(addresses(roster["locations"], ranks, frozen["starts"]))
    assert len(index) == len(cues) == len(ledger) == 72
    for i, (r, q) in enumerate(zip(ledger, cues, strict=True)):
        assert r["i"] == 456 + i and r["book"] == q["edition"] and i == q["i"]
    return frozen, cues, ledger, index


def collect(f, app, lib, cues, ledger, index, rows):
    pictures = [key for vol in lib.volumes for key in vol.identities]
    with ZipFile(f, "w") as bank:
        for i, (cue, q, places) in enumerate(zip(cues, ledger, index, strict=True)):
            physical = {}
            targets = {}
            for k, number in places.items():
                j, n = lib.directory.locate(number)
                book = lib.volumes[j]
                image = pictures[number]
                if image not in physical:
                    stem = f"{i}/{j}"
                    call = desk.emit(
                        app, book, cue["question"], n + 1, stem, bank, False
                    )
                    assert (
                        call["source"] == image == call["record"]["view"]
                        and call["record"]["question"] == q["ink"]
                    )
                    physical[image] = dict(item=call, path=f"{stem}/{n+1}/")
                targets[k] = dict(
                    edition=ed.ALL[j], offset=number, page=n + 1, identity=image
                )
            rows.append(dict(i=i, ink=q["ink"], addresses=targets, physical=physical))
            if (i + 1) % 8 == 0:
                print(
                    i + 1,
                    "questions",
                    sum(len(row["physical"]) for row in rows),
                    "calls",
                    flush=True,
                )


def main(pin):
    t, bind = p.begin(STAGE, *SHARED, *COMPANION, *package.contract(), gpu=True)
    frozen, cues, ledger, index = inputs(pin)
    base = b.read("books", p.BOOKS)
    assert base["reader"] == frozen["observer"]
    assert not torch.cuda.is_initialized()
    torch.set_float32_matmul_precision("highest")
    energy = s.energy()
    start = perf_counter()
    rows = []
    with session.open_reader(writer=True, pin=base["reader"]) as app:
        model = app.about
        ready = perf_counter()
        lib = native.restored(app.eye, base)
        restored = perf_counter()
        ink = c.install(
            p.W / INK, lambda f: collect(f, app, lib, cues, ledger, index, rows)
        )
        measured = s.measure(energy)
    files = {INK: ink, LEDGER: c.rows(p.W / LEDGER, rows)}
    assert len(rows) == 72 and p.rows(dict(files=files), LEDGER) == c.orjson.loads(c.orjson.dumps(rows))
    times = [x["item"] for r in rows for x in r["physical"].values()]
    p.publish(
        STAGE,
        t,
        bind,
        files=files,
        parity=pin,
        rank=c.sha(p.path("rank")),
        model=model,
        logical=len(rows) * len(ARMS),
        actual=len(times),
        arms=ARMS,
        load_s=ready - start,
        restore_s=restored - ready,
        emission=v.timing(times),
        measured=measured,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
