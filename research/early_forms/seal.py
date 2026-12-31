"""Rebuild each competition from all optical votes. Verify actual tapes first."""

from io import BytesIO
from zipfile import ZipFile
from collections import Counter
import sys

from PIL import Image
import numpy as np
from scipy.special import softmax
from research.book_history import directory
from equisymbol.document_eye import earlier as ink
from . import study as t
from .study import c, h
from .write import PROBES


def recover(row, z, used):
    tape = row["encoded"] + ".eqg"
    image = row["image"] + ".png"
    tbytes, b = z.read(tape), z.read(image)
    assert c.digest(tbytes) == row["encoded"] and c.digest(b) == row["image"]
    cells = ink.reading.opaque(tbytes)
    with Image.open(BytesIO(b)) as img:
        assert ink.print_run.recover(img, row["boxes"]) == cells
    assert cells.fingerprint == row["fingerprint"]
    used.update((tape, image))
    return cells


def affine(v, w):
    # Compute the score as three additive expert contributions and three overlaps.
    largest = []
    d = v.shape[-1]
    out = np.zeros(d)
    for j, signals in enumerate(v):
        a, b, c, dot = w[4 * j : 4 * j + 4]
        positive = [s / s.max() if s.any() else s for s in signals]
        log = np.log1p(signals.shape[1] * signals)
        ratio = np.stack(positive)
        largest.append(ratio.max(axis=0))
        out += a * log.mean(0) + b * log.max(0) + c * ratio.mean(0) + dot * ratio.max(0)
    u, vv, y = largest
    out += (
        w[12] * np.minimum(u, vv) + w[13] * np.minimum(u, y) + w[14] * np.minimum(vv, y)
    )
    return softmax(out) if v.any() else out


def competition(p, weights, saved):
    def pooled(x):
        q = x.mean(axis=(0, 1))
        return q / q.sum() if q.any() else q

    expected = {
        "student": affine(p, weights[0]),
        "shuffle": affine(p, weights[1]),
        "bank": pooled(p[2:]),
        "uniform": pooled(p),
    }
    changes = [
        np.abs(expected[k] - saved[i]).max()
        for i, k in enumerate(PROBES)
        if k in expected
    ]
    assert max(changes) < 1e-12 and np.isfinite(saved).all() and saved.min() >= 0
    return max(changes)


def inspect(scores, names, observed, z, used):
    if not scores.any():
        assert observed == {"answer": None, "suggestions": []}
        return 0
    assert abs(scores.sum() - 1) < 1e-12 and scores.min() >= 0
    keys = np.argsort(-scores, kind="stable")[:5]
    expected = [
        {"text": names[i], "probability": float(scores[i])}
        for i in keys
        if scores[i] > 0
    ]
    assert observed["suggestions"] == expected
    cells = recover(observed["answer"], z, used)
    text = "".join(ink.lexicon().known(cell) for cell in cells.cells)
    assert text == names[keys[0]]
    return 1


def restore_channels(reader, cells, recorded):
    """Use the actual optical batch width, preserving every recorded score."""
    width = len(cells)
    if width not in (1, 2):
        raise ValueError("Expected one or two drawings")
    strip, measures, p = reader.observe(cells)
    assert strip == cells and p.shape == (3, width, recorded.shape[-1])
    # The collection recorded the last cell of *each* prefix, not the
    # first cell from within the longer optical batch.
    assert np.array_equal(p[:, -1], recorded[width - 1, :3])
    assert np.array_equal(
        reader.later(measures), recorded[width - 1, 3 + PROBES.index("column")]
    )
    drift = 0.0
    if width == 2:
        assert np.array_equal(p[1:, 0], recorded[0, 1:3])
        drift = float(np.abs(p[0, 0] - recorded[0, 0]).max())
    return p, drift


def audit(writer):
    f = t.read("fit", writer["fit"])
    labels = c.read(t.file(f, t.MODEL))
    _, book = directory.get(t.INDEX)
    names = sorted(set(labels["labels"]) | set(book.names))
    reader = ink.Reader.load(t.file(f, t.MODEL), f["files"][t.MODEL])
    assert tuple(names) == reader.names
    weights = [np.array(f["fits"][k]["weights"]) for k in ("student", "shuffle")]
    assert weights[0].tolist() == labels["weights"]
    roster = t.read("roster", f["roster"])
    entries = c.read(t.file(roster, t.PANELS))
    records = list(c.consume(t.W / t.MARKS, writer["files"][t.MARKS]))
    laws = np.load(t.file(writer, t.CELLS), mmap_mode="r", allow_pickle=False)
    assert len(entries) == len(records) == len(laws) == 144
    assert laws.shape[-1] == len(names) == f["readings"]
    totals = Counter()
    used = set()
    diff = 0.0
    batch_peak = 0.0
    batch_changes = 0
    spaces = Counter()
    with ZipFile(t.file(writer, t.MEDIA)) as z:
        for i, row in enumerate(records):
            src = entries[i]
            assert src == row["sample"] and row["index"] == i
            group = [
                j
                for j, s in enumerate(entries)
                if (s["panel"], s["book"]) == (src["panel"], src["book"])
            ]
            donor = group[(group.index(i) + 1) % len(group)]
            assert donor == row["donor"] != i
            orig = book.by_id[src["book"], src["page"]]["record"]
            assert row["record"] == orig
            for s in (1, 2):
                key = str(s)
                packet = row["widths"][key]
                want = orig["status"] == "ready" and len(orig["items"]) >= s
                assert bool(packet["source"]) == want
                if want:
                    cells = recover(packet["source"], z, used)
                    assert len(cells) == s and [a.digest for a in cells.cells] == [
                        u["sha"] for u in orig["items"][:s]
                    ]
                    totals["returned_" + key] += 1
                    totals["new_shapes"] += packet["source"]["unknown"]
                    totals["drawings"] += s
                    p, drift = restore_channels(reader, cells, laws[i])
                    batch_changes += int(drift > 0.0)
                    batch_peak = max(batch_peak, drift)
                    diff = max(
                        diff, float(competition(p, weights, laws[i, s - 1, 3:-1]))
                    )
                else:
                    assert not laws[i, s - 1, :-1].any()
                for k, arm in packet["arms"].items():
                    if k == "exchanged":
                        assert arm == records[donor]["widths"][key]["arms"]["student"]
                        scores = laws[donor, s - 1, 3]
                    elif k == "full":
                        scores = laws[i, s - 1, -1]
                    else:
                        scores = laws[i, s - 1, 3 + PROBES.index(k)]
                    totals["replies"] += inspect(scores, names, arm, z, used)
                    totals["requested"] += 1
                    if arm["suggestions"] and arm["suggestions"][0]["text"] == " ":
                        spaces[k] += 1
        assert len(used) == len(z.namelist()) == writer["media"] and used == set(
            z.namelist()
        )
    assert totals["requested"] == 144 * 2 * 7
    return dict(
        physical=totals,
        law_error=diff,
        objects=len(used),
        blank=spaces,
        batch_peak=batch_peak,
        batch_changes=batch_changes,
    )


def main(pin):
    tick, bind = t.begin(
        "seal", t.R / "seal.py", t.R / "write.py", t.path("write"), h.R / "directory.py"
    )
    writer = t.read("write", pin)
    t.publish("seal", tick, bind, write=pin, **audit(writer))


if __name__ == "__main__":
    main(*sys.argv[1:])
