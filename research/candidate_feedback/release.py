"""Reopen exactly five terminal fits, without any evaluation labels."""

from equisymbol.ink_span.answer import Model
from equisymbol.candidate_feedback.reader import Reader
from research.branch_reading import release as base
from . import study as a
from .study import b, c, s

ARMS = a.ARMS
MODES = a.READERS
cuts = base.cuts
Archive = base.Archive
RESTRICT = dict(no_passage="passage", no_question="question", silent="feedback")


def code():
    return [
        a.R / "release.py",
        a.S / "reader.py",
        a.R / "fit.py",
        b.S / "runtime.py",
        b.R / "release.py",
        b.S / "forms.py",
        *base.EYES,
        *a.model_files(),
        a.path("roster"),
        *(a.path(k) for k in a.FITS),
    ]


def questions(roster):
    d = a.read("roster", roster)
    rows = list(c.consume(a.W / "questions.gz", d["files"]["questions.gz"]))
    assert len(rows) == d["questions"] and all("index" not in x for x in rows)
    return rows


def same(roster, pins):
    assert set(pins) == set(a.FITS)
    meta = a.read("roster", roster)
    assert meta["enough"] and meta["logic"] and meta["training"] == a.COURSE
    sample, full = base.same(a.SHARED, a.FULL)
    states = {sample["state"], full["state"]}
    fits = {}
    for mode in a.FITS:
        fit = a.read(mode, pins[mode])
        fits[mode] = fit
        assert fit["roster"] == roster and fit["replayed"]
        for k in (
            "course",
            "whole",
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
            "padded_work",
        ):
            assert fit[k] == sample[k], k
        assert fit["feedback"] == ("open" if mode == "open" else "relay")
        if mode == "predict":
            assert (
                fit["teacher"] == a.FULL
                and fit["teacher_observed"] == sample["observed"]
            )
            assert (
                fit["masked_work"] == fit["padded_work"] and fit["erased_positions"] > 0
            )
        else:
            assert fit["teacher"] is None and fit["erased_positions"] == 0
        c.check(a.W / (mode + ".safetensors"), fit["state"])
        states.add(fit["state"])
    assert len(states) == 5
    return fits


def models(roster, pins, device="cuda"):
    fits = same(roster, pins)
    readers = base.models(a.SHARED, a.FULL, device)
    readers.pop("repeat")
    for k, info in fits.items():
        model = Model.restore(
            s.EYE,
            b.optical()["state"],
            a.W / (k + ".safetensors"),
            info["state"],
            device,
        )
        readers[k] = Reader(model, k)
    assert set(readers) == set(MODES)
    return readers
