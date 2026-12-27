"""Physical banks and decision tapes, independent of the publisher's labels."""

import base64
from contextlib import contextmanager
from io import BytesIO
from zipfile import ZipFile, ZipInfo
import numpy as np
from equisymbol.document_eye import observe as v, retina, answer
from . import study as z, pathways as p
from .study import c

BANK = "read-cells.zip"
RECORD = "read-answers.gz"
SCORES = "read-posteriors.zip"


def files():
    return [
        z.R / "evidence.py",
        z.S / "answer.py",
        z.path("reservation"),
        z.path("preflight"),
        z.path("field"),
        z.path("predict"),
        z.R / "streams.py",
        *p.training(),
        *p.primary(),
    ]


def compare(pins):
    items = [z.read(k, sha) for k, sha in zip(p.METHODS, pins, strict=True)]
    for key in (
        "preflight",
        "streams",
        "initial",
        "seed",
        "steps",
        "groups",
        "probes",
        "epochs",
        "mask_final",
        "verified",
    ):
        assert items[0][key] == items[1][key], key
    assert items[1]["verified"]
    assert items[1]["totals"]["teacher"] > 0 and items[0]["totals"]["teacher"] == 0
    return dict(zip(p.METHODS, items))


def units(reservation):
    items = list(z.lines(reservation, "sample.gz"))
    cases = reservation["cases"]
    assert reservation["qualified"] and 96 <= len(items) == len(cases) <= 256
    for j, r in enumerate(items):
        assert r["index"] == j and all(r[k] == val for k, val in cases[j].items())
        r["binary"] = base64.b64decode(r.pop("q"), validate=True)
        assert c.digest(r["binary"]) == r["ink"] and 0 < len(r["binary"]) <= 96 * 128
    return items


@contextmanager
def archive(record, key):
    with ZipFile(z.file(record, key), "r") as fh:
        yield fh


def store(archive, index, arrays):
    b = BytesIO()
    np.savez(b, **arrays)
    source = b.getvalue()
    archive.writestr(ZipInfo(str(index)), source)
    return c.digest(source)


def load(fh, index):
    source = fh.read(str(index))
    with np.load(BytesIO(source), allow_pickle=False) as point:
        return {k: point[k] for k in point.files}, c.digest(source)


def restore(view):
    return answer.Tape(view["frames"], view["rgb"])


def check_shape(unit, view):
    size = tuple(unit["size"])
    n = len(view["coords"])
    assert 0 <= n <= retina.MAXIMUM
    assert view["coords"].shape == (n, 4)
    assert view["readback"].shape == (n,)
    assert view["mark"].shape == (n, v.CHANNELS)
    assert view["ask"].shape == (len(unit["binary"]) // 128, v.CHANNELS)
    assert np.all((view["readback"] >= 0) & (view["readback"] < 7900))
    for k in ("mark", "ask"):
        data = view[k]
        assert np.isfinite(data).all()
        assert np.all((data[:, : v.K] >= -1) & (data[:, : v.K] < 7900))
        assert np.allclose(data[:, v.K : 2 * v.K].sum(1), 1, atol=1e-6)
    assert np.array_equal(view["frames"], retina.frames(view["coords"], size))
    assert np.all((view["frames"][:, 2:] <= size))


def receipt(tape, spots):
    addresses = np.asarray(spots).tolist()
    assert addresses == sorted(set(addresses))
    if addresses:
        assert 0 <= addresses[0] <= addresses[-1] < len(tape)
    return dict(
        stop="complete" if addresses else ("empty" if len(tape) else "no_marks"),
        sites=addresses,
        ink=tape.fingerprint(addresses),
    )


def emit(tape, post, key, mode):
    choices = (
        {"prior": answer.quoted(post)}
        if key == p.WARM
        else answer.select(post, mode == "normal")
    )
    return {
        p.id_of(key, mode, r): receipt(tape, selection)
        for r, selection in choices.items()
    }


def key_of(key, mode):
    return key + "_" + mode
