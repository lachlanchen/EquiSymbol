"""Collect application replies without loading the reference column.

Accept only previously completed calls from the same service release.
Assemble a joint private ledger before evaluating any method.
"""

from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
import json
import sys

from equisymbol.document_eye import runtime
from equisymbol.visual_dialogue import reading
from research.reading_paper.browser import server
import ilm_client
from . import study as s
from .study import c

RESERVE = "2b2d5a180b403bca5bcff0d0ec975bf0b302cd4fd5146c1ed85d0fd9f7fc30a1"
STAGE = "client"
SAVE = "answers.jsonl.gz"
FILE = s.W / "art"
TEMP = s.W / "runs"
BINDINGS = s.W / "admission.json"


def rectangles(mode, r):
    if mode in ("passage", "quote"):
        return r.get("positions", [])
    if mode == "auto":
        return r["rectangles"]
    if mode == "extract":
        return r["evidence"].get("answer_rectangles", [])
    return r["written"][mode]["rectangles"]


def confirm(plate, tape, places):
    marks = reading.opaque(tape)
    runtime.verify(tape, plate, places, marks)
    assert len(marks.cells) == len(places)
    return len(places)


def collect(api, request, q, picture):
    mode = request["mode"]
    assert c.digest(q) == request["question"] and c.digest(picture) == request["source"]
    tic = perf_counter()
    try:
        reply = api.ask(q, picture, mode=mode)
    except ilm_client.ReadingError as exc:
        elapsed = perf_counter() - tic
        if str(exc) not in (
            "Local reader: input",
            "Local reader: size",
            "Local reader: reader",
        ):
            raise
        return dict(
            request,
            elapsed=elapsed,
            server=None,
            error=str(exc).split()[-1],
            stop="rejected",
            complete=False,
            answer=None,
            marks=0,
            files={},
            positions=[],
        )
    elapsed = perf_counter() - tic
    r = reply.record
    assert r["mode"] == ("discuss" if mode == "auto" else mode)
    if mode == "auto":
        assert not r["follow"] and r["number"] == 1 and r["page"] is not None
    files = {}
    places = []
    for name, content in (("ink", reply.glyphs), ("png", reply.picture)):
        if content is not None:
            files[name] = s.raw(FILE / c.digest(content), content)
    if files:
        assert set(files) == {"ink", "png"}
        places = rectangles(mode, r)
        confirm(reply.picture, reply.glyphs, places)
    assert not reply.complete or files
    frame = r.get("written", {}).get(mode, {})
    return dict(
        request,
        elapsed=elapsed,
        server=reply.seconds,
        error=None,
        stop=reply.stop,
        complete=reply.complete,
        answer=reply.text,
        marks=len(places),
        files=files,
        positions=places,
        record=c.digest(
            json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False)
        ),
        evidence_mode=frame.get("arm"),
        picture=r.get("evidence", {}).get("source", {}).get("rgb")
        if mode != "auto"
        else r["page"]["rgb"],
        field_clipped=r.get("evidence", {}).get("source", {}).get("clipped"),
    )


def check(request, row, replay=True):
    assert all(row[k] == v for k, v in request.items()) and row["elapsed"] > 0
    assert row["answer"] is None or isinstance(row["answer"], str)
    parts = row["files"]
    if not parts:
        assert not row["complete"] and not row["marks"]
        return
    assert set(parts) == {"ink", "png"}
    for key in parts.values():
        c.check(FILE / key, key)
    if replay:
        assert (
            confirm(
                (FILE / parts["png"]).read_bytes(),
                (FILE / parts["ink"]).read_bytes(),
                row["positions"],
            )
            == row["marks"]
        )


def describe(rows):
    return dict(
        n=len(rows),
        errors=dict(Counter(r["error"] for r in rows if r["error"])),
        complete=sum(r["complete"] for r in rows),
        visible=sum(bool(r["marks"]) for r in rows),
        stop=dict(Counter(r["stop"] for r in rows)),
        total_seconds=sum(r["elapsed"] for r in rows),
        median_seconds=median(r["elapsed"] for r in rows),
    )


def service(pid):
    state = server(pid, False)
    assert state["gpu"]
    proc = Path("/proc") / pid
    status = (proc / "status").read_text().splitlines()
    mem = next(x for x in status if x.startswith("VmHWM:"))
    return dict(peak_cpu_kib=int(mem.split()[1]))


def main(pid):
    t, b = s.begin(
        STAGE,
        s.path("reserve"),
        Path("ilm_client.py"),
        Path("research/reading_paper/browser.py"),
        *sorted(s.M.glob("*.py")),
        Path("equisymbol/window_system.py"),
        Path("equisymbol/visual_dialogue/reading.py"),
    )
    ticket = s.read("reserve", RESERVE)
    cases, questions = s.inputs(ticket)
    before = service(pid)
    api = ilm_client.Reader(timeout=420)
    info = api.capabilities()
    assert (
        info["quote"]
        and info["passage"]
        and {"extract", "wide", "guided"} <= set(info["about"]["modes"])
    )
    admission = dict(reserve=RESERVE, bindings=b, about=info["about"])
    if not BINDINGS.exists():
        c.save(BINDINGS, admission)
    assert c.read(BINDINGS) == json.loads(json.dumps(admission))
    done = []
    new = 0
    for req in s.plan(cases):
        out = TEMP / f'{req["serial"]:04d}.json'
        if out.exists():
            assert new == 0
        else:
            rec = collect(api, req, questions[req["index"]], s.img(req["source"]))
            c.save(out, rec)
            new += 1
        row = c.read(out)
        check(req, row)
        done.append(row)
        if len(done) % 60 == 0:
            print(len(done), describe(done), flush=True)
    assert len(done) == ticket["draws"] == len(cases) * 12
    groups = {
        name: describe([r for r in done if r["mode"] == name]) for name in s.METHODS
    }
    after = service(pid)
    if (s.W / SAVE).exists():
        assert list(c.consume(s.W / SAVE, c.sha(s.W / SAVE))) == done
    else:
        c.rows(s.W / SAVE, done)
    assert api.capabilities()["about"] == info["about"]
    s.finish(
        STAGE,
        t,
        b,
        reservation=RESERVE,
        files={SAVE: c.sha(s.W / SAVE)},
        summary=groups,
        visible_files=len({k for x in done for k in x["files"].values()}),
        admission=c.sha(BINDINGS),
        before=before,
        after=after,
        new=new,
        completed=len(done),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
