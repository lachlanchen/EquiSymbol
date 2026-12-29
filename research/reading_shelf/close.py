"""Authenticate original emissions from the writer that failed on tuple/list equality.

No model calls, references or changes to the original archive. The timing for
the failed process is independent of the cost of this CPU verification.
"""

from collections import defaultdict
import math
import sys

from equisymbol.document_eye import library, pages
from research.reading_library import patch
from research.document_eye import package
from . import write, grade, study as v
from .study import c, b, ed

FILES = {
    "calls.gz": "e1dc3293fe1befe395bf3c03b33eb1c6a75c38e9fb979e6c9943319b043ec1d8",
    "ink.zip": "3c4e753134a06ef461fd754bdb0ad0b970a6985b5f2d4c90044690d41b4a3d56",
}
UNIT = dict(
    invocation="6091c56f5894488da675981c0c8d5f0d",
    result="exit-code",
    exit=1,
    origin_commit="67573e6b89bd0ef21f3dc18c44a8ba86483ccc9a",
    origin_sha256="79046d25b213ea0c8834e432425c08170501e802bfc25645ddcf34dd1e07d7bd",
    log="57ef527b6121805f9a5a23f0bcf4a62ed53b0566421c4dd1af015eecb3857380",
    wall_s=(9866281589618 - 9866002759170) / 1e6,
    cpu_s=250083157000 / 1e9,
    memory_peak=9860104192,
    swap_peak=0,
    memory_max=20 << 30,
    swap_max=0,
)


def main(pin, prior):
    t, bound = v.begin(
        "write",
        v.R / "close.py",
        v.R / "write.py",
        v.R / "order.py",
        v.R / "grade.py",
        v.R / "native.py",
        v.R / "encode.py",
        v.path("order"),
        v.path("vectors"),
        *[
            b.R / (f + ".py")
            for f in ("book_result", "desk", "write", "whole", "patch")
        ],
        *[b.path(f) for f in ("books", "questions", "editions", "book-write")],
        "research/reading_glance/seal.py",
        *[
            b.S / (f + ".py")
            for f in (
                "library",
                "volume_store",
                "session",
                "companion",
                "alignment",
                "glance",
            )
        ],
        *package.contract(),
        "equisymbol/language.py",
        "equisymbol/reading_recipes.py",
        "equisymbol/visual_dialogue/surface.py",
        "equisymbol/visual_dialogue/sightline.py",
        "equisymbol/visual_dialogue/reading_field.py",
    )
    log = c.check(c.HOME / "equisymbol-shelf-write-29.log", UNIT["log"]).read_text()
    assert (
        "72 questions 112 new calls" in log
        and "REQUESTS)) == out" in log
        and log.rstrip().endswith("AssertionError")
    )
    corrected = (v.R / "write.py").read_text()
    old_code = corrected.replace("c.orjson.loads(c.orjson.dumps(out))", "out")
    assert c.digest(old_code) == UNIT["origin_sha256"]
    base, names, cues, pictures, keys, cache, previous = write.inputs(pin, prior)
    docs, starts, _, _ = v.books(previous["books"])
    assert docs == base
    rows = list(v.rows(dict(files=FILES), "calls.gz"))
    assert len(rows) == 72
    wanted = defaultdict(dict)
    issued = []
    pairs = 0
    for r, cue in zip(rows, cues, strict=True):
        q = patch.render(b"".join(pages.bitmap(k) for k in cue))
        assert pages.identity(q) == r["question"] == keys[r["i"]]
        for k, sub in r["logical"].items():
            book, number, offset = sub["edition"], sub["page"], sub["offset"]
            lo, hi = starts[book]
            assert (
                lo <= offset < hi
                and offset == lo + number - 1
                and pictures[offset] == sub["rgb"]
            )
            row = r["sent"][sub["rgb"]]
            if "issued" in row:
                assert (
                    row["issued"]["page"] == number
                    and row["stem"] == f'{r["i"]}/{book}/{number}/'
                )
            wanted[book][number] = sub["rgb"]
            pairs += 1
        issued.extend(x["issued"] for x in r["sent"].values() if "issued" in x)
    assert pairs == 360 and len(issued) == 112
    for book, roster in wanted.items():
        with library.pdf(library.source(ed.book(book))) as raw:
            for number, digest in roster.items():
                assert pages.identity(library.render(raw, number - 1)) == digest
    assert all(math.isfinite(r["seconds"]) and r["seconds"] > 0 for r in issued)
    # Each Answer.record stores tuples of address triples and sole feedback IDs.
    # JSON has arrays, even when the in-memory representation was a tuple.
    example = issued[0]["record"]["answer"]
    rebuilt = dict(example, boundaries=[tuple(x) for x in example["boundaries"]])
    assert rebuilt != example and c.orjson.loads(c.orjson.dumps(rebuilt)) == example
    distinct = sum(len(row["sent"]) for row in rows)
    record = dict(
        order=pin,
        previous=prior,
        files=FILES,
        writer=previous["writer"],
        eye=previous["system"],
        issued=len(issued),
        reused=distinct - len(issued),
        logical=pairs,
        distinct=distinct,
        new_time=v.timing(issued),
        load_s=None,
        restore_s=None,
        measure=None,
    )
    _, counts = grade.replies(record)
    assert sum(r["seconds"] for r in issued) < UNIT["wall_s"]
    v.publish(
        "write",
        t,
        bound,
        **record,
        original_process=UNIT,
        verification=dict(
            counts=counts,
            original_pages=sum(map(len, wanted.values())),
            original_questions=72,
            note="CPU closure after tuple/list equality failed following the last answer. Outputs unchanged. Process totals observed separately. Startup split and board reading unavailable.",
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
