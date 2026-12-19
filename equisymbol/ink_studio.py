"""Write from visual requests on the local Book desk.

The browser supplies visible inputs and optional visible history. There is
no hidden session lookup, prompt template, cached answer or model router.
"""

from __future__ import annotations

from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
from threading import RLock
from time import perf_counter

import torch

from radial.stream_folio import Folio
from . import visual_workspace as wire
from . import write_tied as ink
from .continuation import History
from .tied_language import TOTAL
from .field import Pages

UI = Path(__file__).with_name("ink_ui")
STUDY = ink.ROOT / "evidence/stream-v1/tied-writing"
MAX = 4096
QUESTIONS = 32
FEEDBACK = 256


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected writing release")
    return json.loads(data)


def release(decision, verification):
    trial = checked(STUDY / "decision.json", decision)
    interface = checked(STUDY / "interface.json", verification)
    if (
        interface["decision"] != decision
        or interface["freeze"] != trial["freeze"]
        or interface["roster"] != trial["news"]
        or len(interface["cases"]) != 14
        or interface["weights"] != trial["inventory"]["writer_weights"]
        or trial["inventory"]["total"] != TOTAL
    ):
        raise ValueError("Require a verified visual writing model")
    return dict(
        weights=interface["weights"],
        decision=decision,
        interface=verification,
        entries=trial["inventory"]["total"],
        experimental=True,
    )


def open_cpu(binding):
    opts = ink.parser().parse_args(
        ["--sha256", binding["weights"], "--output", "unused"]
    )
    obj = ink.restore(opts)
    info = obj.inventory()
    if (
        info["writer_weights"] != binding["weights"]
        or info["total"] != binding["entries"]
    ):
        raise ValueError("Restored a different writer")
    return obj


def material(m, parts):
    if not isinstance(parts, list) or not 1 <= len(parts) <= QUESTIONS:
        raise ValueError("Supply a sequence of 1 to 32 prompt fragments")
    if sum(isinstance(p, dict) and "image" in p for p in parts) > 2:
        raise ValueError("At most two photographs per field")
    seen = []
    n = 0
    for rep in parts:
        part = wire.part(rep)
        scene = m.prepare(part)
        n += len(scene)
        if n > MAX:
            raise ValueError("Use a shorter question or page")
        seen.append(scene)
    return m.prepare(*seen)


def history(data):
    if data is None:
        return History()
    if not isinstance(data, dict) or set(data) != {"frames", "events", "through"}:
        raise ValueError("Require both the visible answer and the corresponding events")
    events = data["events"]
    if (
        not isinstance(events, list)
        or len(events) > 2048
        or not isinstance(data["frames"], list)
    ):
        raise ValueError("Bad answer history")
    cells = wire.part({"frames": data["frames"]}) if data["frames"] else Folio(())
    return History(cells, tuple(events)).through(data["through"])


def assemble(model, req):
    wire.check(req, "question", "source", "history", "edits", "maximum", "spelling")
    fields = dict(
        question=material(model, req["question"]),
        source=None if req.get("source") is None else material(model, req["source"]),
        history=history(req.get("history")),
    )
    size = len(fields["question"]) + 4
    if fields["source"] is not None:
        size += 2 + len(fields["source"])
    if size > MAX:
        raise ValueError("The prompt exceeds the combined 4,096 positions")
    edits = req.get("edits", [])
    if not isinstance(edits, list) or len(edits) > 64:
        raise ValueError("Use at most 64 changed marks")
    seen = set()
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"field", "position", "mark"}:
            raise ValueError("Specify the field, mark position and replacement")
        k = edit["field"]
        if not isinstance(k, str) or k not in fields or fields[k] is None:
            raise ValueError("No such field in the request")
        n = len(fields[k].visual) if k == "history" else len(fields[k])
        j = wire.index(edit["position"], 0, n)
        if (k, j) in seen:
            raise ValueError("Specify one edit per position")
        seen.add((k, j))
        if not isinstance(edit["mark"], dict) or not set(edit["mark"]) <= {
            "text",
            "mark",
        }:
            raise ValueError("Replace with one typed or photographed mark")
        mark = wire.part(edit["mark"])
        if isinstance(mark, str):
            patch = model.prepare(mark)
            if len(patch) != 1:
                raise ValueError("A replacement must occupy exactly one position")
            mark = patch.working.cells[0]
        fields[k] = fields[k].replace(j, mark)
    return fields


def visual_result(model, req):
    t = perf_counter()
    limit = wire.index(req.get("maximum", 96), 1, FEEDBACK + 1)
    spell = req.get("spelling", True)
    if not isinstance(spell, bool):
        raise ValueError("Use a boolean spelling option")
    fields = assemble(model, req)
    h = fields["history"]
    if len(h.events) + limit > 2048:
        raise ValueError("Choose an earlier boundary or fewer new decisions")
    prepared = perf_counter()
    pages = Pages()
    if req["op"] == "ink.view":
        report = dict(
            question=ink.panel(pages, "question", fields["question"]),
            source=ink.panel(pages, "source", fields["source"]),
            feedback=ink.deposit(pages, "prefix", h.visual),
            prefix_events=h.events,
            read_only=True,
        )
        seconds = None
    else:
        ans = model(
            fields["question"],
            source=fields["source"],
            history=h,
            maximum=limit,
            pictures_only=not spell,
        )
        seconds = perf_counter() - prepared
        report = ink.archive(pages, fields, ans, spell=spell, walsh=spell)
        # A returned history can include lifted pictures that cannot be spelled.
        if report["continuation"] is not None:
            total = h.extend(ans.reply)
            report["resume"] = dict(
                **pages.add("resume", total.visual), events=total.events
            )
    report.update(
        prepare_seconds=prepared - t,
        write_seconds=seconds,
        maximum=limit,
        files=wire.seal(pages),
    )
    return report


class Workspace:
    """The existing reader handles its original actions. The writer is explicit."""

    def __init__(self, reader, binding, *, restore=open_cpu):
        self.reader = reader
        self.binding = binding
        self.restore = restore
        self.lock = RLock()

    @cached_property
    def pen(self):
        return self.restore(self.binding)

    @torch.inference_mode()
    def submit(self, req):
        if not isinstance(req, dict):
            raise ValueError("Expected a request")
        if req.get("op") == "ink.info":
            wire.check(req)
            return self.binding
        if req.get("op") not in ("ink.view", "ink.write"):
            if self.reader is None:
                raise ValueError("Use a writing operation")
            return self.reader.submit(req)
        with self.lock:
            t = perf_counter()
            model = self.pen
            ready = perf_counter()
            result = visual_result(model, req)
            result.update(writer=self.binding, load_seconds=ready - t)
            return result


def attach(server):
    if "/study" in server.files:
        original, mime = server.files["/study"]
        link = b'<a href="/write">Write</a>'
        if link not in original:
            server.files["/study"] = (
                original.replace(b"<nav>", b"<nav>" + link, 1),
                mime,
            )
    for name, asset, mime in (
        ("/write", "index.html", "text/html"),
        ("/write.js", "app.js", "text/javascript"),
        ("/write.css", "style.css", "text/css"),
    ):
        server.files[name] = ((UI / asset).read_bytes(), mime + "; charset=utf-8")
    return server


def main(argv=None):
    from . import read_articles as before

    parser = before.study.parser()
    parser.description = __doc__
    parser.add_argument("--writing-decision", required=True)
    parser.add_argument("--writing-interface", required=True)
    opt = parser.parse_args(argv)
    if opt.device != "cpu":
        parser.error("This local service runs on one CPU only")
    spec = release(opt.writing_decision, opt.writing_interface)
    app = before.workspace(opt)
    try:
        with before.study.Desk(Workspace(app, spec), opt.port) as service:
            attach(service)
            print(service.url + "/write", flush=True)
            service.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()
