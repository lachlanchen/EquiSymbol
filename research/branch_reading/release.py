"""Frozen source-only comparisons. Evaluation labels are absent from this interface."""

from zipfile import ZipInfo
from equisymbol.branches import runtime
from equisymbol.ink_span.answer import Model
from . import study as b
from .study import s, c

MODES = ("shared", "repeat", "full")
ARMS = MODES + ("reverse", "no_question", "no_passage", "both")
RESTRICT = {"no_question": "question", "no_passage": "passage", "both": "both"}
EYES = (
    "equisymbol/visible_reply.py",
    "equisymbol/visual_dialogue/reading_edition.py",
    "equisymbol/visual_dialogue/print_run.py",
    "equisymbol/visual_dialogue/ink.py",
    "equisymbol/visual_dialogue/reading.py",
    "radial/ilm/tokens.py",
    "radial/stream_exchange.py",
    "radial/stream_folio.py",
    "equisymbol/visual_workspace.py",
)


def code():
    return [
        b.R / "release.py",
        b.S / "forms.py",
        b.S / "runtime.py",
        *b.model_files(),
        *EYES,
    ]


def cuts(arm, fields):
    return fields[:2] + fields[2:][::-1] if arm == "reverse" else fields


def questions(roster):
    d = b.read("roster", roster)
    rows = list(c.consume(b.W / "questions.gz", d["files"]["questions.gz"]))
    assert len(rows) == d["requests"] and all("index" not in x for x in rows)
    return rows


def same(shared, full):
    a, f = b.read("shared", shared), b.read("full", full)
    for k in (
        "whole",
        "course",
        "initial",
        "order",
        "grouping",
        "sizes",
        "observed",
        "steps",
        "learning_rate",
        "dropout",
        "batch",
        "seed",
        "trainable",
        "total",
        "microbatches",
    ):
        assert a[k] == f[k], k
    assert a["whole"] == b.WHOLE and a["total"] == 85836590
    assert a["replayed"] and f["replayed"] and a["state"] != f["state"]
    return a, f


def models(shared, full, device="cuda"):
    a, f = same(shared, full)
    models = {}
    for mode, info in (("shared", a), ("full", f)):
        m = Model.restore(
            s.EYE,
            b.optical()["state"],
            b.W / (mode + ".safetensors"),
            info["state"],
            device,
        )
        models[mode] = runtime.Reader(m, mode)
    models["repeat"] = runtime.Reader(models["shared"].model, "repeat")
    return models


class Archive:
    def __init__(self, z):
        self.z = z
        self.seen = set()

    def add(self, data, suffix):
        if data is None:
            return None
        key = c.digest(data)
        name = key + suffix
        if name not in self.seen:
            self.z.writestr(ZipInfo(name), data)
            self.seen.add(name)
        return key

    def pack(self, response):
        return response.record | {
            "packet": self.add(response.payload, ".eqg"),
            "answer": self.add(response.image, ".png"),
        }
