"""Independently read every prediction through its saved marks before scoring."""

from collections import Counter
from io import BytesIO
from math import isfinite
import sys
from zipfile import ZipFile
from PIL import Image
from equisymbol.paired_stream import PairedStrip
from equisymbol.written_numbers.forms import Form, MAX_MARKS
from equisymbol.answer_runs.tape import BARRIER
from . import study as s, course, emit, observe, panel
from .study import c


def recover(tape, ans, read):
    trace = ans["trace"]
    actions = ans["actions"]
    stop = ans["stop"]
    eos = stop == "eos"
    assert trace and stop in ("eos", "limit")
    n = len(actions)
    assert 0 <= n <= MAX_MARKS and (n == MAX_MARKS) == (not eos)
    if n:
        packet = read(ans["output"])
        sheet = PairedStrip.loads(packet)
        assert sheet.original == sheet.reading
        keys = tuple(tape.ink.address(x) for x in sheet.original.cells)
        assert keys == tuple(actions) == tape.observed(packet)
        assert tape.ink.display(packet) == ans["text"]
    else:
        packet = None
        assert not ans["output"] and ans["text"] == ""
    body = []
    for i, step in enumerate(trace):
        k, top, p, peak, proposal = step
        assert (
            proposal == top == k
            and isinstance(k, int)
            and not isinstance(k, bool)
            and 0 <= k < tape.abc.count
        )
        assert (k == 0) == (eos and i == len(trace) - 1)
        assert p == peak and isfinite(p) and 0 < p <= 1
        if k:
            path = tape.abc.paths[k]
            assert tuple(actions[len(body) : len(body) + len(path)]) == path
            feedback, drawn = tape.abc.feedback(tape.ink, k)
            assert feedback == k and path == tuple(drawn)
            body.extend(drawn)
    assert body == actions
    assert tape.abc.recover(tape.ink, packet, ans["widths"]) == [
        t[0] for t in trace if t[0]
    ]
    assert len(trace) == len(ans["widths"]) + eos


def inspect(tape, req, d, photos, ink):
    assert req["picture"] == d["picture"] and req["typed"] == d["typed"]
    assert req["key"] == d["key"]
    typed = panel.contents(photos, req["typed"], "eqr")
    assert typed == panel.contents(ink, d["typed"], "eqr")
    assert PairedStrip.loads(typed) == panel.palette().typed(req["text"])
    own, _ = observe.reading(tape, typed)
    assert own == d["typed_print"]
    n = 0
    if req["picture"]:
        raw = panel.contents(photos, req["picture"], "png")
        if d["status"] == "read":
            image = Image.open(BytesIO(raw)).convert("RGBA")
            packet = panel.contents(ink, d["view"], "eqr")
            geo = d["evidence"]
            assert geo["size"] == list(image.size) and geo["image"] == c.digest(
                image.tobytes()
            )
            for box, cell in zip(
                geo["cuts"], PairedStrip.loads(packet).original.cells, strict=True
            ):
                x, y, r, b = box
                assert 0 <= x < r <= image.width and 0 <= y < b <= image.height
                assert (r - x, b - y) == (cell.width, cell.height)
                assert image.crop(tuple(box)).tobytes() == cell.rgba
                n += 1
            actual, _ = observe.reading(tape, packet)
            assert actual == d["observed"]
        else:
            assert d["status"] == "camera" and not d["view"] and not d["evidence"]
    else:
        assert d["status"] == "font" and req["unprintable"] and not d["view"]
    return n


def main(pin):
    t, b = s.begin(
        "reopen", *emit.CODE, s.R / "reopen.py", c.check(s.path("emit"), pin)
    )
    doc = s.read("emit", pin)
    picture = s.read("observe", doc["observe"])
    assert picture["panel"] == doc["panel"]
    data = s.read("panel", doc["panel"])
    tape = course.previous.tapes()
    roster = list(s.rows(data, panel.QUESTIONS))
    fields = list(s.rows(picture, observe.OBSERVED))
    assert len(fields) == len(roster) == 900
    marks = {}
    for q in roster:
        assert q["source"] == c.digest(q["text"])
    total = Counter()
    with ZipFile(s.file(data, panel.PIXELS)) as photos, ZipFile(
        s.file(picture, observe.SHOTS)
    ) as ink:
        for req, d in zip(roster, fields, strict=True):
            total["crops"] += inspect(tape, req, d, photos, ink)
            for view, k in (("typed", "typed"), ("picture", "view")):
                key = d[k]
                if key and key not in marks:
                    marks[key] = tape.observed(panel.contents(ink, key, "eqr"))
                    total["input_fields"] += 1
            total["source_questions"] += 1
        assert set(ink.namelist()) == {key + ".eqr" for key in marks}
        assert len(ink.namelist()) == len(marks) == picture["members"]
    seen = set()
    logs = iter(s.rows(doc, emit.REPLIES))
    checks = {}
    rules = {m: Form(tape, m) for m in ("number", "work")}
    with ZipFile(s.file(doc, emit.INK)) as z:

        def read(key):
            seen.add(key + ".eqr")
            return panel.contents(z, key, "eqr")

        for stage in ("frozen", "trained"):
            ctr = checks[stage] = {mode: Counter() for mode in rules}
            for item in fields:
                for view, key in (("typed", item["typed"]), ("picture", item["view"])):
                    row = next(logs)
                    assert (
                        row["key"] == item["key"]
                        and row["model"] == stage
                        and row["view"] == view
                        and row["packet"] == key
                    )
                    if not key or not marks[key]:
                        assert not row["answers"] and row["status"] == (
                            "blank" if key else item["status"]
                        )
                        total["missing"] += 2
                        continue
                    assert row["marks"] == len(marks[key]) and row["blocked"] == marks[
                        key
                    ].count(BARRIER)
                    plans = {k: rule.plan(marks[key]) for k, rule in rules.items()}
                    assert row["lengths"] == {k: len(p.line) for k, p in plans.items()}
                    if not all(p.within for p in plans.values()):
                        assert not row["answers"] and row["status"] == "width"
                        total["missing"] += 2
                        continue
                    assert row["status"] == "ready" and set(row["answers"]) == set(
                        plans
                    )
                    for mode, out in row["answers"].items():
                        recover(tape, out, read)
                        log = ctr[mode]
                        log.update(
                            input=len(plans[mode].line),
                            issued=1,
                            empty=int(out["output"] is None),
                            decisions=len(out["trace"]),
                            marks=len(out["actions"]),
                        )
                        log[out["stop"]] += 1
                        total["reopened"] += 1
                        total["decisions"] += len(out["trace"])
                        total["returned"] += len(out["actions"])
            for m in rules:
                assert dict(ctr[m]) == doc["modes"][stage][m]["counts"]
            print(stage, total, flush=True)
        assert set(z.namelist()) == seen and len(z.namelist()) == doc["members"] == len(
            seen
        )
        assert next(logs, None) is None
    assert (
        total["reopened"] == doc["trials"]
        and total["reopened"] + total["missing"] == doc["requested"] == 7200
    )
    s.finish(
        "reopen",
        t,
        b,
        emit=pin,
        modes=checks,
        counts=total,
        panel=doc["panel"],
        observe=doc["observe"],
        complete=total["missing"] == 0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
