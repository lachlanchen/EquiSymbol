"""Reconstruct all answers from physical ink, all reading quotes from the source."""

from collections import Counter
import sys
from zipfile import ZipFile
from research.answer_runs import verify as book
from research.phrase_ink import verify as phrase
from research.written_numbers import reopen as number
from . import emit, study as s
from .emit import a, t, d
from .study import c

CODE = [
    *emit.CODE,
    s.R / "verify.py",
    a.s.R / "verify.py",
    t.s.R / "verify.py",
    d.s.R / "reopen.py",
    "research/ink_translation/verify.py",
]


def check_rows(k, doc, tape):
    stats = Counter()
    seen = set()
    rows = list(s.rows(doc, k + ".gz"))
    counts = doc["trials"][k]
    assert len(rows) == counts["rows"]
    with ZipFile(s.file(doc, k + ".zip")) as z:

        def read(key):
            blob = z.read(key + ".eqr")
            assert c.digest(blob) == key
            seen.add(key)
            return blob

        if k == emit.A:
            camera = a.s.read("camera", emit.CAMERA)
            for i, (r, site) in enumerate(
                zip(rows, a.units(camera, tape), strict=True)
            ):
                meta, q, _ = site
                assert meta["index"] == i and all(
                    r[key] == v for key, v in meta.items()
                )
                fields = a.fields(q, Counter())
                assert all(r[key] == v for key, v in fields.items())
                if fields["missing"]:
                    assert r["answer"] is None
                    stats["unavailable"] += 1
                else:
                    book.check(site, read, r["answer"], "page", tape, stats, None)
            for x, y in (
                ("sealed", "issued"),
                ("decisions", "steps"),
                ("ink", "marks"),
                ("citations", "located"),
                ("constrained", "constrained"),
                ("ambiguous", "ambiguous"),
            ):
                assert stats[x] == counts["tally"][y]
        elif k == emit.T:
            reader, _, keys, _ = t.questions()
            for i, (r, key) in enumerate(zip(rows, keys, strict=True)):
                assert i == r["index"] and list(key) == r["runs"]
                phrase.inspect(
                    r["answer"], tape.abc, reader.ink, z, seen, stats, emit.T_MODE
                )
            for tag in ("marks", "decisions"):
                assert stats[tag] == counts["tally"][tag]
        else:
            assert k == emit.D
            camera = emit.number_sources()
            for r, (meta, forms) in zip(rows, d.entries(camera, tape), strict=True):
                assert all(r[key] == v for key, v in meta.items())
                assert r["answers"].keys() == forms.keys()
                for mode, response in r["answers"].items():
                    number.recover(tape, response, read)
                    stats[mode] += 1
                    stats["decisions"] += len(response["trace"])
                    stats["marks"] += len(response["actions"])
            for mode in d.MODES:
                assert stats[mode] == counts["tally"][mode]["issued"]
            for name in ("decisions", "marks"):
                assert stats[name] == sum(
                    counts["tally"][mode][name] for mode in d.MODES
                )
        assert len(z.namelist()) == len(seen) == counts["packets"]
        assert set(z.namelist()) == {key + ".eqr" for key in seen}
    return dict(unique=len(seen), **stats)


def main(pin):
    clock, b = s.begin("verify", *CODE, c.check(s.path("outputs"), pin))
    doc = s.read("outputs", pin)
    assert s.read("fit", doc["fit"])["terminal"] == doc["terminal"]
    tape = a.course.tapes()
    checks = {}
    for name in emit.KEYS:
        checks[name] = check_rows(name, doc, tape)
        print(name, checks[name], flush=True)
    s.finish("verify", clock, b, outputs=pin, terminal=doc["terminal"], checks=checks)


if __name__ == "__main__":
    main(*sys.argv[1:])
