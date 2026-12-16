"""Exclude every normalized 47-character run in the evaluation documents."""

from __future__ import annotations

import ctypes as c
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from research import enroll_stream_votes as dv, stream_held as held
from research.pooled_reader import index as old
from research.visual_reading import reserve as vr
from research.stream_legend import read, sha

SOURCE = Path(__file__).with_name("runs.cpp")
SQUAD = Path(".local/squad/dev-v1.1.json")
SQUAD_SHA = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
PRINTED = "7bf937095d6f9520817ce55997aa9a28ed3a8b2a5a2dfd135cd623a4eacf3a16"


def array(s):
    if sys.byteorder != "little" or len(s) >= 2**32 - 1:
        raise ValueError("UTF-32LE index capacity")
    return s.encode("utf-32le")


class Runs:
    """Owned, aligned scalar buffer. Compare full windows even on a hash collision."""

    def __init__(self, texts):
        self.index = None
        with TemporaryDirectory() as t:
            lib = Path(t) / "runs.so"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-fPIC",
                    "-shared",
                    str(SOURCE),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
            self.lib = c.CDLL(str(lib))
        self.lib.index_runs.argtypes = (c.c_char_p, c.c_uint32)
        self.lib.index_runs.restype = c.c_void_p
        self.lib.hit.argtypes = (c.c_void_p, c.c_char_p, c.c_uint32)
        self.lib.hit.restype = c.c_bool
        self.lib.release.argtypes = (c.c_void_p,)
        self.lib.release.restype = None
        self.data = (0x110000).to_bytes(4, "little").join(array(t) for t in texts)
        if len(self.data) // 4 >= 2**32 - 1:
            raise ValueError("Too many scalars")
        self.index = self.lib.index_runs(self.data, len(self.data) // 4)
        if self.index is None:
            raise MemoryError("Could not build exclusion index")

    def __del__(self):
        if getattr(self, "index", None):
            self.lib.release(self.index)

    def hit(self, s):
        return self.lib.hit(self.index, array(s), len(s))


def raw(files):
    for name, docs in files:
        for article in docs:
            for row in article["paragraphs"]:
                yield name, row["context"], [q["question"] for q in row["qas"]]


def collections():
    yield "squad", read(SQUAD)["data"]
    for f in ("cmrc2018/cmrc2018_dev.json", "drcd/DRCD_dev.json"):
        yield f, read(old.pairs.raw(f))["data"]
    yield "dureader", dv.raw()
    for lang in ("en", "zh"):
        yield "mlqa-" + lang, held.exam("mlqa-" + lang)
        yield "xquad-" + lang, read(held.RAW / ("xquad." + lang + ".json"))["data"]


def pins():
    if not __debug__ or sha(SQUAD) != SQUAD_SHA:
        raise ValueError("Expected the same evaluation collection")
    assert {k: sha(dv.RAW / k) for k in dv.DATA} == dv.DATA
    xquad = {f"xquad.{k}.json": sha(held.RAW / f"xquad.{k}.json") for k in ("en", "zh")}
    assert all(held.FILES[k] == value for k, value in xquad.items())
    return dict(
        squad=SQUAD_SHA,
        earlier=old.pairs.sources(),
        dureader=dv.DATA,
        transfer=vr.PREVIOUS,
        printed=PRINTED,
        xquad=xquad,
    )


class Screen:
    def __init__(self):
        self.binding = pins()
        self.guard, self.normalize = old.pairs.protected()
        self.reject = held.Reject()
        self.q = set()
        texts = set()
        self.totals = {}

        def remember(corpus, p, qs):
            words = self.totals.setdefault(corpus, dict(documents=0, questions=0))
            words["documents"] += 1
            words["questions"] += len(qs)
            self.q.update(map(held.norm, qs))
            texts.add(held.norm(p))

        for source, rows in (
            ("transfer", vr.first.inputs(vr.PREVIOUS)),
            ("printed", vr.inputs(PRINTED)),
        ):
            for r in rows:
                remember(source, r["passage"], r["questions"])
        for record in raw(collections()):
            remember(*record)
        self.runs = Runs(sorted(texts))
        assert all(self.runs.hit(p) for p in texts if len(p) >= 47)
        self.stats = dict(
            collections=self.totals, questions=len(self.q), passages=len(texts), run_length=47
        )

    def check(self, s, question=False):
        norm = held.norm(s)
        if not norm:
            return "empty"
        if question and norm in self.q:
            return "exam_question"
        if self.runs.hit(norm):
            return "exam_run"
        if self.reject.check(s) is not None:
            return "held_phrase"
        if self.guard.overlaps(s):
            return "guard"
        return None
