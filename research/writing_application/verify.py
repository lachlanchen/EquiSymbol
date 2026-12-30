"""Reconstruct both readings from the visible pixels and the released glyph packets."""

from collections import Counter
from io import BytesIO
import sys
from zipfile import ZipFile
from PIL import Image
from . import study as s
from .study import c, a, A, examples


def validate_png(photo, saved):
    with Image.open(BytesIO(photo)) as u, Image.open(BytesIO(saved)) as v:
        assert (
            u.size == v.size
            and u.convert("RGBA").tobytes() == v.convert("RGBA").tobytes()
        )


def check_fresh(external, record, files, archive):
    if external["code"]:
        return False
    other = external["record"]
    payloads = {n: archive.read(key) for n, key in external["files"].items()}
    assert all(c.digest(data) == external["files"][k] for k, data in payloads.items())
    s.audit(other, payloads.__getitem__)
    assert external["stdout"] == {
        k: dict(
            stop=r["stop"],
            glyphs=len(r["trace"]),
            text=(r["proposed"] or {}).get("text"),
        )
        for k, r in other["answers"].items()
    }
    equal = other == record and payloads == files
    assert external["same"] == equal
    return equal


def main(pin):
    begin = c.start()
    run = s.closed("run", pin)
    inventory = list(s.roster())
    stats = {v: {n: Counter() for n in a.NAMES} for v in s.METHODS}
    rows = []
    records = {}
    changes = Counter()
    verified = 0
    with ZipFile(A / "replies.zip") as archive:
        assert run["unique"] == len(archive.namelist())
        used = set()
        for j, (call, files) in enumerate(s.samples(pin)):
            i, slot = divmod(j, len(s.METHODS))
            key, body, q, expected = inventory[i]
            view = s.METHODS[slot]
            assert (i, key, view) == (call["example"], call["source"], call["view"])
            used.update(call["payloads"].values())
            used.update(call["originals"])
            r = call["record"]
            seen = records.setdefault(i, {})
            seen[view] = r
            if i == 0 and view == "picture":
                fresh = check_fresh(run["external"], r, files, archive)
                used.update(run["external"].get("files", {}).values())
            notes = {}
            if r is not None:
                assert not call["error"]
                counts = s.audit(r, files.__getitem__)
                if view == "picture":
                    for field, h in zip(
                        ("page", "question"), call["originals"], strict=True
                    ):
                        photo = archive.read(h)
                        assert c.digest(photo) == h
                        validate_png(photo, files[field + ".png"])
                if view in ("typed", "ids", "glyphs"):
                    for k, reference in (("page", body), ("question", q)):
                        if r["documents"][k]["input"]["text"] != reference:
                            changes[view + "-unreadable-input"] += 1
                for n, reply in r["answers"].items():
                    text = (reply["proposed"] or {}).get("text")
                    correct = reply["stop"] in ("complete", "eos") and examples.equal(
                        text, expected
                    )
                    notes[n] = dict(counts[n], complete_exact=correct)
                    stats[view][n].update(counts[n])
                    stats[view][n].update(
                        calls=1,
                        complete_exact=int(correct),
                        caps=int(reply["stop"] == "cap"),
                        empty=int(not reply["trace"]),
                        unreadable=int(text is None and bool(reply["trace"])),
                    )
                    verified += 1
            else:
                assert call["error"] and not files
                for n in a.NAMES:
                    stats[view][n].update(errors=1)
            rows.append(
                dict(
                    example=i,
                    view=view,
                    source=key,
                    truth=expected,
                    error=call["error"],
                    answers=notes,
                )
            )
        assert used == set(archive.namelist())
    assert len(rows) == 60 and len(records) == 12
    agreements = []
    for i, bundle in records.items():
        assert tuple(bundle) == s.METHODS
        for base, alt in (
            ("typed", "ids"),
            ("typed", "glyphs"),
            ("picture", "reentry"),
        ):
            u, v = bundle[base], bundle[alt]
            source = bool(
                u
                and v
                and all(
                    u["documents"][k]["proposed"]["packet"]
                    == v["documents"][k]["input"]["packet"]
                    for k in ("page", "question")
                )
            )
            same = {k: bool(source and s.paths(u)[k] == s.paths(v)[k]) for k in a.NAMES}
            agreements.append(dict(example=i, control=alt, same=same, inputs=source))
    totals = {
        k: sum(all(o["same"].values()) for o in agreements if o["control"] == k)
        for k in ("ids", "glyphs", "reentry")
    }
    path = "addresses.jsonl.gz"
    h = c.rows(A / path, rows)
    assert list(c.consume(A / path, h)) == rows
    print(
        "result",
        c.save(
            A / "result.json",
            dict(
                bindings=c.pins([A / "run.json", s.R / "verify.py", s.R / "study.py"]),
                files={path: h},
                primary=pin,
                verified=verified,
                comparisons=agreements,
                cases=12,
                report=stats,
                readback=changes,
                reproduced=totals,
                reentry=totals["reentry"] == 12,
                first_reproduced=fresh,
                cost=c.cost(begin),
            ),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
