"""Optical, spatial and arithmetic checks before reading a reference."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import sys
from zipfile import ZipFile
import numpy as np
from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run
from equisymbol.document_eye import bonds, connected, retina
from research.document_eye import evidence
from research.reading_neighbors.seal import positions
from . import study as s, write as w
from .study import photos


def files():
    return [s.path("write"), s.R / "seal.py", photos.prior.R / "seal.py", *w.contract()]


def full_decision(law):
    """Compute every length with a separate maximum over all the sites.

    The discounted measures are computed by a vectorized Python recurrence.
    No C++ routine or upper bound enters the search.
    """
    x, wts = bonds.points()
    n = len(law.p)
    a = np.array([np.ones_like(x) * (1 - law.p[0]), np.ones_like(x) * law.p[0]])
    b = np.array([np.ones_like(x), np.ones_like(x)])
    tilt = np.array([b[0], x])
    low = np.empty((n, len(x)))
    high = np.empty_like(low)
    low[0] = a[1]
    high[-1] = 1.0
    for i, t in enumerate(law.transitions):
        a = t.T @ (a * tilt)
        low[i + 1] = a[1]
        b = law.transitions[n - i - 2] @ (b * tilt)
        high[n - 2 - i] = b[1]
    moment = (low * high).T.copy()
    gap = float(np.abs(moment.T - law.moments()).max())
    assert gap < 1.0e-11
    best = -1.0
    arg = []
    for at in range(1, n + 1, 64):
        sizes = np.arange(at, min(at + 64, n + 1))
        scores = (2 * wts * x[None, :] ** sizes[:, None]) @ moment
        ordered = np.sort(scores, axis=1)[:, ::-1]
        total = np.cumsum(ordered, axis=1)[np.arange(len(sizes)), sizes - 1]
        i = int(np.argmax(total))
        if float(total[i]) > best:
            best = float(total[i])
            arg = np.sort(np.argsort(-scores[i], kind="stable")[: sizes[i]]).tolist()
    return arg, best, gap


def board(i, name, item, src, labels, z, seen, counts):
    assert item["page"] == src.index
    spots = item["sites"]
    assert spots == sorted(set(spots))
    meta = src.data
    record = meta["frames"]
    n = len(record)
    assert all(0 <= j < n for j in spots)
    assert record[spots].tolist() == item["frames"]
    stop = "complete" if spots else "empty" if n else "no_marks"
    assert item["stop"] == stop
    assert set(item["readings"]) == {"mark", "predict"}
    for arm, spelling in item["readings"].items():
        values = meta[arm][spots]
        assert spelling == "".join(labels[int(x[x[5:10].argmax()])] for x in values)
    if not spots:
        assert not item["files"] and not item["locations"]
        counts.update(empty=1)
        return
    members = {f"{i}/{name}.{suffix}": suffix for suffix in ("eqg", "png")}
    assert set(item["files"]) == set(members) and not seen.intersection(members)
    seen.update(members)
    streams = {}
    for key, suffix in members.items():
        value = z.read(key)
        assert sha256(value).hexdigest() == item["files"][key]
        streams[suffix] = value
    packed = Carrier.receive(lexicon(), streams["eqg"])
    assert not packed.corrections
    expected = Folio(
        tuple(
            Glyph.from_image(src.image.crop(tuple(frame))) for frame in item["frames"]
        )
    )
    assert packed.ink == expected
    with Image.open(BytesIO(streams["png"])) as proof:
        assert print_run.recover(proof, item["locations"]) == expected
    counts.update(
        replies=1,
        marks=len(spots),
        pixels=sum((a - x) * (b - y) for x, y, a, b in item["frames"]),
    )


def decisions(current, donor, fields, trial, labels, album, seen, counts, audits):
    i = current.index
    assert (
        trial["index"] == i
        and trial["source"] == current.stem["source"]
        and trial["ink"] == current.stem["question"]
    )
    assert set(fields) == set(w.VIEWS) and set(trial["outputs"]) == set(w.MODES)
    assert np.array_equal(
        retina.frames(current.data["coords"], current.image.size),
        current.data["frames"],
    )
    for key, x in fields.items():
        page = donor if key == "other_p" else current
        question = donor if key == "other_q" else current
        assert x.dtype == np.float32 and np.isfinite(x).all()
        n = len(page.data["mark"]) if len(question.data["ask"]) else 0
        assert x.shape == (n, 16)
        if key == "independent":
            assert np.all(x[:, -1] == 0)
        if n:
            connected.law(x)
    for name, item in trial["outputs"].items():
        assert item["question"] == (donor if name == "other_q" else current).index
        board(
            i,
            name,
            item,
            donor if name == "other_p" else current,
            labels,
            album,
            seen,
            counts,
        )
        counts["attempts"] += 1
        decision = None
        if name == "predict":
            expected = current.stem["delivered"]["mark"]["sites"]
        elif name == "field":
            expected = positions(fields["coupled"][:, :-1])
        else:
            x = fields[name if name in w.VIEWS else "coupled"]
            if len(x):
                expected, decision = w.solve(name, x)
                if decision and i < 8:
                    law = connected.law(x, break_links=name == "broken")
                    rec, top, error = full_decision(law)
                    assert rec == expected and abs(top - decision["reward"]) < 1.0e-10
                    audits.append(
                        dict(
                            index=i,
                            arm=name,
                            tried=len(decision["visited"]),
                            n=len(x),
                            error=error,
                            delta=abs(top - decision["reward"]),
                        )
                    )
            else:
                expected = []
        assert item["sites"] == expected and decision == item["decision"]
        if decision is not None:
            counts["searched"] += len(decision["visited"])
            counts["pruned"] += decision["pruned"]


def main(pin):
    t, b = s.start("seal", *files())
    doc = s.read("write", pin)
    old, _, panels, labels = w.original(doc["seal"])
    assert doc["reservation"] == s.ROSTER and doc["modes"] == list(w.MODES)
    report = {}
    for panel, group in panels.items():
        rows = s.rows(doc, w.table(panel))
        count = Counter()
        seen = set()
        cases = []
        with ZipFile(s.file(doc, w.album(panel))) as album:
            for (current, donor), trial in zip(
                w.inputs(old, panel, *group), rows, strict=True
            ):
                i = current.index
                fields, sha = evidence.load(album, i)
                assert sha == trial["arrays"]
                seen.add(str(i))
                decisions(
                    current, donor, fields, trial, labels, album, seen, count, cases
                )
                if i % 64 == 63:
                    print(panel, i + 1, flush=True)
            assert seen == set(album.namelist()) and len(seen) == len(album.namelist())
        assert (
            count["attempts"]
            == len(group[0]) * len(w.MODES)
            == count["replies"] + count["empty"]
        )
        report[panel] = dict(count=count, scan=cases)
        print(panel, dict(count), len(cases), flush=True)
    s.finish("seal", t, b, write=pin, files=doc["files"], panels=report, verified=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
