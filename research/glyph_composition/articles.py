"""Authenticate the three input populations before writing a single answer.

The original shelf receives exactly the heading chosen from question pixels.
No new article selection is permitted on the repeated cohort. All comparisons
are on unchanged supplied or single-visit pages, including explicit misses.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from radial.ilm.library import Library
from radial.stream_folio import Folio
from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA, camera
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.enroll_ilm_singles import unpack
from research import stream_written_cases as plan
from research.visual_subjects import library as old
from equisymbol.book_composer import Shelf, projection, subject
from equisymbol.strip_writer import prompt
from . import source as d, new_pages as new, dictionary as mix

FRESH = "8b6144bcec7497bf3991acacc1505ba46395afe47bf13a6acd672a90e393fc5f"
GENERAL = "3b332177c432e420d24ec6378a44d86137e9087f726e1331d4b813409c752be4"
PRIOR = "d0288b100e153df000d54857fe3842a1b568cbfbc41fe82499456122392ced8b"
MAPPING = (
    Path(".local/stream-v1/visual-phrases/shared.safetensors"),
    "0d0e4f23e2e7e78841924d285159a560101bdbb2b7de3146d8aa7e9591995a38",
)
TITLES = (old.MODEL, "b9e3ad786e85176a8306b972d642bc262b43e117be3ac3aca4a8d3e1495b7486")
PUBLIC = d.OUT / "inputs.json"
FILES = [
    d.CODE / "articles.py",
    "equisymbol/visual_subjects.py",
    "equisymbol/book_composer.py",
    "equisymbol/strip_writer.py",
    "equisymbol/learned_query.py",
    "equisymbol/context_reader.py",
    "radial/stream_folio.py",
    "radial/stream_reading_pixels.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_typebank.py",
    "radial/stream_tape.py",
    "radial/ilm/library.py",
    "radial/stream_dialogue_binding.py",
    "research/stream_written_cases.py",
    "research/visual_subjects/library.py",
    "research/locate_ilm_library.py",
    "research/enroll_ilm_singles.py",
]


def bind():
    if (
        not __debug__
        or sha(CAMERA) != CAMERA_SHA
        or sha(MAPPING[0]) != MAPPING[1]
        or sha(old.MODEL) != TITLES[1]
        or sha(old.FREEZE) != PRIOR
    ):
        raise ValueError("Check the pre-existing visual reader")
    return dict(
        fresh=FRESH,
        broad=GENERAL,
        previous=PRIOR,
        camera=CAMERA_SHA,
        mapping=MAPPING[1],
        titles=TITLES[1],
        code={str(k): sha(k) for k in FILES},
    )


@dataclass(frozen=True)
class Request:
    kind: str
    number: int
    layout: str
    question: Folio
    article: Folio | None
    source: Folio | None

    def key(self):
        return dict(
            kind=self.kind,
            number=self.number,
            layout=self.layout,
            question=self.question.fingerprint,
            article=self.article.fingerprint if self.article is not None else None,
            source=self.source.fingerprint if self.source is not None else None,
        )


def create(system, kind, i, layout, q, p):
    return Request(kind, i, layout, q, p, None if p is None else prompt(system.joint, p, q))


def fresh(src):
    for j, family in enumerate(new.requests(FRESH)):
        pages = {k: unpack(src.joint, p["wire"], p["page"]) for k, p in family["pages"].items()}
        for t, row in enumerate(family["questions"]):
            q = unpack(src.joint, row["wire"], row["source"])
            for layout in new.SHEETS:
                yield create(src, "new", j * 4 + t, layout, q, pages[layout])


def broad(src):
    for j, row in enumerate(mix.cases(GENERAL)):
        p = unpack(src.joint, row["page"], row["source"])
        q = unpack(src.joint, row["ask"], row["question"])
        r = create(src, "dictionary", j, "printed", q, p)
        assert len(r.source) == row["length"]
        yield r


def original(src, proof=None):
    doc, stored, registry = old.verify(PRIOR)
    assert doc["bindings"]["weights"] == TITLES[1]
    _, questions, editions = plan.books.projections(plan.transfer.SHEETS)
    art = {row["example"]: row for row in editions if row["layout"] == "intact"}
    assert len(art) == len(questions) == 1024
    gen = old.located.questions(src, registry)
    for i, (entry, prev) in enumerate(zip(gen, stored, strict=True)):
        q = entry.page.cells
        assert entry.uid == prev["uid"] == str(i) and q.fingerprint == prev["question"]
        assert q == src.recall(art[i]["packet"]) == src.paper(questions[i]["question"])
        found = old.located.restore(src.joint, prev)
        if proof is not None:
            proof(i, q, found, prev)
        yield create(src, "earlier", i, "given", q, src.recall(art[i]["article"]))
        yield create(src, "earlier", i, "opened", q, found)


def cases(src, proof=None):
    yield from fresh(src)
    yield from broad(src)
    yield from original(src, proof)


def describe(h, r):
    h.update(repr(tuple(r.key().items())).encode() + b"\n")


def verify(pin):
    if not pin or sha(PUBLIC) != pin:
        raise ValueError("Bind the sealed input sequence")
    doc = read(PUBLIC)
    if doc["bindings"] != bind():
        raise ValueError("Changed request projection")
    return doc


@torch.inference_mode()
def main():
    t = perf_counter()
    root = cpu()
    if PUBLIC.exists():
        raise FileExistsError(PUBLIC)
    bound = bind()
    src = plan.Sources()
    eye = camera()
    adapter = projection(*MAPPING)
    agent = subject(eye, adapter, TITLES)
    evidence = read(old.FREEZE)
    stats = dict(verified=0, opened=0, absent=0, title_seconds=0.0, maximum_drift=0.0)
    h = sha256()
    three = {}
    with closing(plan.app.library()) as stock:
        service = Library(agent, Shelf(src.joint, stock), model=agent.reader)

        def inspect(i, q, found, prev):
            start = perf_counter()
            visit = service.visit(q)
            stats["title_seconds"] += perf_counter() - start
            actual = visit.reference.record()
            earlier = prev["reference"]
            for key in ("question", "left", "right", "address", "title"):
                assert actual[key] == earlier[key], (i, key)
            for key in ("probability", "second"):
                stats["maximum_drift"] = max(stats["maximum_drift"], abs(actual[key] - earlier[key]))
            if visit.entry is None:
                assert found is None and prev["visit"]["status"] == "absent"
                stats["absent"] += 1
            else:
                assert found == visit.entry.page and prev["visit"]["record"] == visit.entry.identity
                assert (
                    prev["visit"]["status"] == "found" and prev["visit"]["source"] == found.fingerprint
                )
                stats["opened"] += 1
            stats["verified"] += 1

        count = 0
        for req in cases(src, inspect):
            describe(h, req)
            rec = three.setdefault(req.kind, dict(rows=0, marked=0, above=0, positions=0, maximum=0))
            n = len(req.source) if req.source is not None else 0
            rec["rows"] += 1
            rec["marked"] += int(n > 0)
            rec["above"] += int(n > 4096)
            rec["positions"] += n
            rec["maximum"] = max(n, rec["maximum"])
            count += 1
            if count % 512 == 0:
                print(req.kind, count, stats["verified"], round(perf_counter() - t, 2), flush=True)
    assert stats["verified"] == 1024 and stats["opened"] == 917 and stats["absent"] == 107
    assert count == 5120
    assert [z["rows"] for z in three.values()] == [1024, 2048, 2048]
    assert sum(z["marked"] for z in three.values()) == 5013
    dims = {
        who: sum(p.numel() for p in net.parameters())
        for who, net in (("camera", eye), ("mapping", adapter), ("reader", agent.head))
    }
    storage = {
        k: Path(v).stat().st_size
        for k, v in read(Path(plan.app.BASE))["library"].items()
        if k in ("file", "pictures")
    }
    assert storage == evidence["shelf_bytes"]
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] <= 5400
    write(
        PUBLIC,
        dict(
            bindings=bound,
            order=h.hexdigest(),
            inputs=three,
            original=stats,
            entries=dims,
            index_bytes=storage,
            cost=cost,
        ),
    )
    print("terminal", three, stats, cost, sha(PUBLIC), flush=True)


if __name__ == "__main__":
    main()
