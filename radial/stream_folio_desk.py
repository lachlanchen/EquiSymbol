"""Stateless reader for several questions on one observed page.

Run with the same arguments and weights as radial.stream_visual_desk.
The /folio page and the /visual writer share one in-process model.
"""

from __future__ import annotations

from time import perf_counter

import orjson
import torch

from equisymbol.reading_session import Session
from radial.stream_folio import Glyph
from . import stream_visual_desk as previous

ui = previous.ui
OP = "folio"
MAX_QUERIES = 8
MAX_EDITS = 16


def inspect(obj):
    allowed = {"op", "bundle", "source", "questions", "edits", "from", "anonymous"}
    if not isinstance(obj, dict) or set(obj) - allowed or obj.get("op") != OP:
        raise ValueError("Invalid page request")
    questions = obj.get("questions")
    if not isinstance(questions, list) or not 1 <= len(questions) <= MAX_QUERIES:
        raise ValueError("Ask one to eight separate questions")
    anonymous = obj.get("anonymous", False)
    if not isinstance(anonymous, bool):
        raise ValueError("Choose pictures or pictures plus spelling")
    edits = obj.get("edits", [])
    if not isinstance(edits, list) or len(edits) > MAX_EDITS:
        raise ValueError("Supply at most 16 changes to a page")
    if edits and not isinstance(obj.get("from"), str):
        raise ValueError("Apply a change to a measured page")
    return questions, edits, anonymous


def intervene(session, page, edits):
    used = set()
    for change in edits:
        if not isinstance(change, dict) or set(change) != {"at", "put"}:
            raise ValueError("Expected a position and a single replacement")
        i, part = change["at"], change["put"]
        if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(page) or i in used:
            raise ValueError("Each changed position must occur once in the page")
        if not isinstance(part, dict) or set(part) not in ({"mark"}, {"text"}):
            raise ValueError("Mark a single sign or type one letter")
        mark = ui.part(part)
        if not isinstance(mark, Glyph):
            if len(mark) != 1:
                raise ValueError("Type one sign or upload a single picture")
            cells = session.model.prepare(mark).working.visual.cells
            if len(cells) != 1:
                raise ValueError("The sign does not occupy a single cell")
            mark = cells[0]
        page = page.replace(i, mark)
        used.add(i)
    return page


def output(result, speak):
    reply = result.answer
    row = dict(stop=result.stop, score=result.score)
    if reply is not None:
        row.update(
            start=reply.left,
            end=reply.right,
            selected=ui.display(reply.visual),
            observed=ui.display(reply.evidence),
            concentration=reply.probability,
        )
        if speak:
            row.update(ui.labels(reply.visual.cells))
    return row


@torch.inference_mode()
def read(bench, obj):
    questions, edits, anonymous = inspect(obj)
    source = ui.part(obj.get("source"))
    session = Session(bench.model)
    start = perf_counter()
    page = session.open(source)
    camera = perf_counter() - start
    if not 0 < len(page) < 960:
        raise ValueError("Use a shorter, legible page with fewer than 960 positions")
    original = page.glyphs(original=True)
    if "from" in obj and obj["from"] != original.fingerprint:
        raise ValueError("The page changed. Read the new page before replacing a glyph.")
    page = intervene(session, page, edits)
    working = page.glyphs()
    rows = []
    for q in questions:
        question = ui.part(q)
        t = perf_counter()
        reply = page.ask(question)
        elapsed = perf_counter() - t
        row = output(reply, not anonymous)
        row["seconds"] = elapsed
        rows.append(row)

    proposed = ui.display(working)
    if not anonymous:
        proposed.update(ui.labels(working.cells))
    out = dict(
        event=OP,
        policy=session.engine.policy.kind,
        anonymous=anonymous,
        model=bench.inventory,
        rows=rows,
        original=ui.display(original),
        working=proposed,
        boxes=page.field.region(0, len(page)),
        changes=[i for i, _ in page.field.changes],
        camera_seconds=camera,
    )
    out["seconds"] = perf_counter() - start
    return out


class Studio(previous.Studio):
    def handle(self, obj, send):
        if obj.get("op") != OP:
            return super().handle(obj, send)
        inspect(obj)
        with self.agent.guard:
            response = read(self.visual, obj)
            send(orjson.loads(orjson.dumps(response, option=orjson.OPT_SERIALIZE_NUMPY)))


def install():
    previous.install()
    base = ui.current.base
    for ext, mime in ((".html", "text/html"), (".css", "text/css"), (".js", "text/javascript")):
        path = "/folio" + ("" if ext == ".html" else ext)
        base.UI[path] = (mime + "; charset=utf-8", base.FOLDER / ("folio" + ext))
    original = ui.ROOT / "evidence/stream-v1/one-model/examples/print.png"
    if original.is_file():
        base.UI["/folio-coat.png"] = ("image/png", original)
    base.Desk = Studio


if __name__ == "__main__":
    install()
    ui.current.base.main()
