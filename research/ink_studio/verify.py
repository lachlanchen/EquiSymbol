"""Compare the signed visual writer's HTTP and Python decisions on the same inputs."""

from __future__ import annotations

from base64 import b64encode, b64decode
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from socket import create_connection
import sys
from threading import Thread
from time import perf_counter
from urllib.request import Request, urlopen

from PIL import Image
import torch

from equisymbol import ink_studio as studio, study
from equisymbol.continuation import History
from equisymbol.field import Pages
from radial import stream_visible_reply as pen
from radial.ilm.tokens import Pieces, vocabulary
from radial.stream_folio import Folio, Glyph
from research.stream_legend import read, sha, write
from research.tied_writing import workbench as wb

ROOT = studio.STUDY.parent / "ink-studio"
REPORT = ROOT / "http.json"
DESIGN = "e80d673caf98ff93b6758dd2103871a3382f46aacbdc4329f8897c699e8b0ea1"
ink = studio.ink


def payload(b):
    return b64encode(b).decode("ascii")


def json_form(x):
    return json.loads(json.dumps(x, allow_nan=False))


def post(url, data):
    request = Request(
        url + "/page",
        json.dumps(data).encode(),
        {"Origin": url, "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as r:
        assert r.status == 200 and r.headers["Cache-Control"] == "no-store"
        return json.load(r)


@contextmanager
def serving(workspace):
    with studio.attach(study.Desk(workspace)) as server:
        listener = server.server_address
        t = Thread(target=server.serve_forever)
        t.start()
        try:
            yield server.url
        finally:
            server.shutdown()
            t.join(timeout=30)
            assert not t.is_alive()
    try:
        conn = create_connection(listener, timeout=1)
    except ConnectionRefusedError:
        pass
    else:
        conn.close()
        raise AssertionError("The verification port is still in use")


def check_frames(obj, files, tape):
    assert obj["count"] == len(tape)
    ordered = tuple(files[f] for f in obj["frames"])
    physical = Folio.join(ordered) if ordered else Folio(())
    assert physical == tape.strip_labels() and physical.fingerprint == obj["fingerprint"]
    if "ink" in obj:
        assert ink.unpack(files[obj["ink"]]) == physical
    return tuple(payload(frame) for frame in ordered)


def check_steps(report, result, prior):
    offset, entries = 0, []
    visits = 0
    citations = report["citations"]
    assert len(result.visual) == len(citations) == len(result.evidence)
    for step, event in enumerate(report["actions"]):
        n, op = event["width"], event["verb"]
        assert event["offset"] == offset
        if op == pen.HALT:
            assert n == 0 and step + 1 == len(report["actions"])
            visits += 1
            continue
        if op == pen.DRAW:
            assert n == 1
            entries.append("stamp")
        elif op == pen.LIFT:
            assert n == event["end"] - event["begin"] + 1 > 0
            entries.append(n)
        else:
            assert op in (pen.FIND, pen.BREAK) and n == 0
            entries.append("field" if op == pen.BREAK else "lookup")
        for j in range(offset, offset + n):
            rec = citations[j]
            assert rec["step"] == step
            assert rec["emitted"] == result.visual.cells[j].digest
            assert rec["observed"] == result.evidence.cells[j].digest
            if op == pen.DRAW:
                assert rec["action"] == "draw" and rec["address"] is None
            else:
                assert rec["action"] == "lift" and rec["field"] in ("question", "source")
                field = getattr(result, rec["field"])
                k = rec["position"]
                assert rec["address"]["position"] == k
                assert field.working.cells[k] == result.visual.cells[j]
                assert field.original.cells[k] == result.evidence.cells[j]
        offset += n
    assert (visits == 1) == (result.reply.stop == "eos")
    assert offset == len(citations) and entries == report["boundaries"]["events"]
    assert list(prior.events) == report["prefix_events"]
    if report["continuation"]:
        assert report["resume"]["events"] == list(prior.events) + entries


def compare(
    url,
    model,
    binding,
    key,
    parts,
    question,
    cap,
    *,
    prior=History(),
    history=None,
    edits=(),
    spell=True,
    original=None,
):
    req = dict(
        op="ink.write", question=parts, maximum=cap, spelling=spell, edits=edits, history=history
    )
    answer = post(url, req)
    assert answer["writer"] == binding
    fields = dict(question=question, source=None, history=prior)
    result = model.write(**fields, maximum=cap, pictures_only=not spell)
    pages = Pages()
    record = json_form(ink.archive(pages, fields, result, spell=spell, walsh=spell))
    for name, value in record.items():
        assert answer[name] == value, (key, name)
    assert ("spelling" in answer) == spell
    if original is not None:
        assert original["prompt"] == question.working.visual.fingerprint
        assert original["output"] == result.visual.fingerprint
        assert original["stop"] == result.reply.stop
        saved = wb.OUT / original["case"] / "result.json"
        assert sha(saved) == original["result"]
        for name in ("answer", "actions", "stop", "boundaries", "citations", "spelling", "evidence"):
            assert answer[name] == read(saved)[name], (key, name)
    files = {}
    for name, blob in answer["files"].items():
        b = b64decode(blob["data"], validate=True)
        assert sha256(b).hexdigest() == blob["sha256"]
        files[name] = b
    assert all(files[k] == v for k, v in pages.files.items())
    working = check_frames(answer["question"]["working"], files, question.working.visual)
    check_frames(answer["question"]["original"], files, question.original.visual)
    check_frames(answer["feedback"], files, prior.visual)
    check_frames(answer["evidence"], files, result.evidence)
    visible = check_frames(answer["answer"], files, result.visual)
    check_steps(answer, result, prior)
    if answer["continuation"]:
        total = prior.extend(result.reply)
        continued = check_frames(answer["resume"], files, total.visual)
        events = answer["resume"]["events"]
        meta = json.loads(files["history.json"])
        assert meta["events"] == events and meta["fingerprint"] == total.visual.fingerprint
    else:
        continued = events = None
    spelling = answer.get("spelling", {})
    packet = spelling.get("field")
    if packet:
        assert list(ink.codes.decode(files[packet]).ids) == spelling["tokens"]
    item = dict(
        case=key,
        observed=question.original.visual.fingerprint,
        input=question.working.visual.fingerprint,
        history=prior.visual.fingerprint,
        prefix_events=len(prior.events),
        answer=result.visual.fingerprint,
        evidence=result.evidence.fingerprint,
        stop=result.reply.stop,
        actions=len(answer["actions"]),
        marks=len(result.visual),
        lifts=sum(c["action"] == "lift" for c in answer["citations"]),
        decision_sha256=sha256(json.dumps(answer["actions"], sort_keys=True).encode()).hexdigest(),
        spelling=spell,
        complete_packet=bool(packet),
        prepare_write_seconds=answer["prepare_seconds"] + answer["write_seconds"],
    )
    print(key, len(result.visual), result.reply.stop, flush=True)
    return item, working, visible, continued, events, result


def verify(url, ws, samples, cli):
    binding = ws.binding
    assert post(url, {"op": "ink.info"}) == binding
    model = ws.pen
    screens = {}
    for path in ("/write", "/write.js", "/write.css", "/study"):
        with urlopen(url + path, timeout=5) as r:
            page = r.read()
            assert page and r.status == 200
            if path == "/study":
                assert b'href="/write"' in page
            screens[path] = sha256(page).hexdigest()
    rows = []

    def stage(*args, **kwargs):
        result = compare(url, model, binding, *args, **kwargs)
        rows.append(result[0])
        return result

    first_scan = True
    for key, _, image, text, limit, _, _ in samples:
        if image is None and not key.startswith("news-"):
            continue
        parts = [dict(text=text)]
        if image is not None:
            parts.insert(0, dict(image=payload(image)))
        question = model.prepare(text) if image is None else model.prepare(image, text)
        rec, working, visible, frames, events, result = stage(
            key, parts, question, limit, original=cli[key]
        )
        if image is None:
            ids = list(vocabulary().encode(text))
            for source, encoded, plain in (
                ("tokens", ids, Pieces.native(ids)),
                ("walsh", payload(ink.codes.encode(ids)), Pieces.native(ids)),
                ("glyphs", list(working), question.working.visual.strip_labels()),
            ):
                msg = [{"frames" if source == "glyphs" else source: encoded}]
                row = stage(key + "-" + source, msg, model.prepare(plain), limit)[0]
                assert all(row[k] == rec[k] for k in ("input", "answer", "stop", "decision_sha256"))
            continue
        if not first_scan:
            continue
        first_scan = False
        mark = Image.new("RGBA", (43, 29), (127, 91, 80, 3))
        for pos in range(1, 26):
            mark.putpixel((pos + 2, pos), (42, 172, 52, 255))
            mark.putpixel((40 - pos, pos), (25, 14, 109, 255))
        buf = BytesIO()
        mark.save(buf, format="PNG")
        symbol = Glyph.from_image(mark)
        patch = dict(field="question", position=0, mark=dict(mark=payload(buf.getvalue())))
        modified = question.replace(0, symbol)
        assert modified.working.cells[0] == symbol.anonymous()
        changed = stage(key + "-change", parts, modified, limit, edits=[patch], spell=False)[0]
        assert changed["input"] != rec["input"] and changed["observed"] == rec["observed"]
        # Undo on the stateless wire drops the edit and reruns the original camera.
        # observe_again is a different operation: insert the unprocessed scan as
        # an explicit Edit. Its decision metadata must remain distinguishable.
        observed = modified.observe_again(0)
        assert observed.working.cells[0].digest == question.original.cells[0].digest
        assert observed.hits != question.hits
        clean = model.prepare(image, text)
        assert clean.working.visual == question.working.visual
        restored = stage(key + "-restore", parts, clean, limit)[0]
        assert all(restored[k] == rec[k] for k in ("input", "answer", "stop", "decision_sha256"))
        if visible:
            assert events and frames
            h = History.from_reply(result.reply)
            choose = next(k for k in range(1, len(events) + 1) if len(h.through(k).visual))
            pre = h.through(choose)
            request = dict(frames=frames, events=events, through=choose)
            plain = stage(
                key + "-keep", parts, question, 16, prior=pre, history=request, spell=False
            )[0]
            edited = pre.replace(0, symbol)
            assert edited.visual.cells[0] == symbol.anonymous()
            altered = stage(
                key + "-resume",
                parts,
                question,
                16,
                prior=edited,
                history=request,
                edits=[patch | dict(field="history")],
                spell=False,
            )[0]
            assert altered["history"] != plain["history"]
            assert h.visual == result.visual.strip_labels()
            lifted = stage(
                key + "-reopen", [dict(frames=visible)], model.prepare(h.visual), 16, spell=False
            )[0]
            assert lifted["input"] == rec["answer"]
    return screens, rows


@torch.inference_mode()
def main(pin, interface):
    t0 = perf_counter()
    root = wb.src.bounds(4, False)
    if REPORT.exists() or sha(ROOT / "protocol.md") != DESIGN:
        raise ValueError("Require the registered check and an unused result address")
    binding = studio.release(pin, interface)
    bench = read(wb.REPORT)
    assert bench["protocol"] == wb.PLAN == sha(wb.news.PUBLIC / "interface.md")
    for src in wb.CODE:
        assert bench["sources"][Path(src).name] == sha(src)
    bound, records = wb.c.closed(bench["freeze"])
    assert bound["weights"] == binding["weights"]
    samples = list(wb.panel(bound, records[wb.c.NEW]))
    cli = {row["case"]: row for row in bench["cases"]}
    assert len(cli) == len(samples) == 14
    assert set(cli) == {case[0] for case in samples}
    desk = studio.Workspace(None, binding)
    with serving(desk) as url:
        screens, rows = verify(url, desk, samples, cli)
    assert len(rows) in (18, 21)
    assert len(rows) == len({r["case"] for r in rows})
    budget = wb.src.receipt(root, t0)
    assert budget["seconds"] < 3600 and budget["swap_bytes"] == 0
    report = dict(
        design=DESIGN,
        sources={
            Path(f).name: sha(f)
            for f in (__file__, studio.__file__, study.__file__, ink.__file__, studio.wire.__file__)
        },
        screens=screens,
        release=binding,
        requests=rows,
        cost=budget,
    )
    write(REPORT, report)
    print("verified", len(rows), sha(REPORT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
