"""Reconstruct each visual cell and the exact whole subject after every image record is sealed."""

from copy import copy
from itertools import chain
from radial.ilm.paper import photo
from research.line_eye import run, measures, compare as earlier
from research.line_context import collect as run2, typed, screens
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read

PRIOR = "35e59cf2d63be176fd0350e9b76d4283bd9f2e69b2c2ee442c3b430c5e192e65"


def setups(pin, typing):
    manifest = run2.seal(pin)
    second = list(typed.selections(typing))
    assert sha(earlier.REPORT) == PRIOR
    report = read(earlier.REPORT)
    assert report["freeze"] == run2.EARLIER
    a = measures.Audit(report["control"])
    b = copy(a)
    b.panel = screens.load(typed.BROWSER)
    b.canonical = second
    b.q = list(screens.text_inputs())
    assert len(b.q) == len(second) == 1024
    return manifest, a, b, load_rows(earlier.GRADES, report["grades"])


def grade(pin, typing):
    manifest, base, second, prior = setups(pin, typing)
    sent = 0
    for j, (item, *rows) in enumerate(
        zip(run2.roster("repeat"), *(run2.records(manifest, m) for m in run2.METHODS), strict=True)
    ):
        c, i, face, key, raw = item
        current = run.signature(c, i, face, key)
        assert all(all(row[k] == v for k, v in current.items()) for row in rows)
        audit = second if c == run2.MORE else base
        meta, text, desired, expected = audit.answer(c, i, face, key)
        image = photo(raw)
        scores = {
            m: audit.scores(text, desired, expected, image, row)
            for m, row in zip(run2.METHODS, rows, strict=True)
        }
        out = dict(**current, **meta, answers=scores)
        if c != run2.MORE:
            ref = next(prior)
            assert all(ref[k] == v for k, v in chain(current.items(), meta.items()))
            assert all(ref["answers"][k] == scores[k] for k in run2.CONTROLS)
        yield out
        sent += 1
        if (j + 1) % 256 == 0:
            print("verified", j + 1, flush=True)
    assert sent == run2.COUNT and next(prior, None) is None
