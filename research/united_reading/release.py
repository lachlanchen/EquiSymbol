"""Verify one common training history before reading either panel."""

from equisymbol.united import Reader
from research.branch_reading import release
from . import study as u
from .study import b, c, w, s


CONTROLS = {"normal": "none", "no_question": "question", "no_passage": "passage"}


def code():
    return [
        *release.code(),
        "equisymbol/united.py",
        u.R / "release.py",
        s.R / "panels.py",
        s.R / "read.py",
        w.path("course"),
        b.path("course"),
        b.path("roster"),
        s.file("panels"),
        b.path("full"),
        *(u.path(k) for k in u.FITS),
    ]


def endpoints(mix, transfer):
    first, last = u.read("mix", mix), u.read("transfer", transfer)
    _, full = u.teachers()
    for key in (
        "screen",
        "initial",
        "order",
        "grouping",
        "steps",
        "sizes",
        "schedule",
        "random_final",
        "dropout",
        "seed",
        "learning_rate",
        "trainable",
        "total",
        "replayed",
    ):
        assert first[key] == last[key], key
    assert (
        first["state"] != last["state"] and first["total"] == full["total"] == 85836590
    )
    assert first["teachers"] == [] and last["teachers"] == [b.WHOLE, u.FULL]
    assert u.read("screen", first["screen"])["clean"] == {"novels": 182, "exams": 93}
    assert first["replayed"] == ["span", "option"] and first["steps"] == 18726
    assert last["trainable"] == 78364418
    assert len({v["final"] for v in [first, last, full]}) == 3
    return dict(sequential=full, mix=first, transfer=last)


def photos():
    return s.load("panels", w.SPLIT[0]), b.read("course", u.OPTION)["roster"]


def restore(key, states, device="cuda"):
    if key not in u.ARMS:
        raise ValueError(key)
    file = (
        b.W / "full.safetensors"
        if key == "sequential"
        else u.W / (key + ".safetensors")
    )
    return Reader.restore(
        s.EYE, b.optical()["state"], file, states[key]["state"], device
    )


def metadata():
    return dict(course=[u.SPAN, u.OPTION], reference=u.FULL)


def check_files(data):
    assert data["roster"] == metadata()
    assert data["requests"] == dict(interval=3300, panel=3638)
    assert data["responses"] == 3 * (3300 + 3 * 3638)
    assert set(data["files"]) == {"pictures.zip", "panel.gz", "interval.gz"}
    for name, pin in data["files"].items():
        c.check(u.W / name, pin)
