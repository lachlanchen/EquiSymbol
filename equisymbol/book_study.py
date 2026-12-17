"""Read or write against a supplied page or one article chosen from the request.

Both paths share their optics. Calls are explicit, with no topic matcher,
prompt expansion, post-generation rewriting or second answer attempt.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from secrets import token_hex
from time import perf_counter

import torch

from radial.ilm.library import Library
from radial.stream_selection_base import lexicon
from radial.write_glyphs import library

from . import visual_workspace as room
from .book_composer import Shelf, Volumes, subject
from .measured_ink import Title
from .strip_writer import Writer
from .strip_memory import Incremental
from .visible_reply import Display, material


TITLES = (
    Path("evidence/stream-v1/visual-subjects/subject.safetensors"),
    "b9e3ad786e85176a8306b972d642bc262b43e117be3ac3aca4a8d3e1495b7486",
)


def reader(kind, manifest, digest, device, *, point=False):
    if point and (kind != "phrase" or str(device) != "cpu"):
        raise ValueError("The value-free path requires the CPU phrase model")
    if kind == "page":
        from .whole_page import Reader as Net
    elif kind == "evidence":
        from .geometry_system import System as Net
    elif point:
        from .point_page import PointSystem as Net
    elif kind == "phrase":
        from .phrase_system import System as Net
    else:
        raise ValueError("Expected a phrase, evidence or page reader")
    return Net.load(Path(manifest), digest, device=device)


def attach(base, joint, *, bundle=None):
    lines = base if hasattr(base, "projector") else base.lines
    eye = lines.language.writer.writer.camera
    original = subject(eye, lines.projector, TITLES)
    table = lines.cache
    fast = Title(original, table)
    if bundle is None:
        return fast, None, None
    path, expected = bundle
    path = Path(path)
    raw = path.read_bytes()
    if not expected or sha256(raw).hexdigest() != expected:
        raise ValueError("Book writer manifest mismatch")
    desc = json.loads(raw)
    if (
        desc["format"] != "equisymbol.strips.v1"
        or desc["titles"] != TITLES[1]
        or desc["table"] != table.signature
    ):
        raise ValueError("Wrong visual writer, title reader or optics")

    def ref(role):
        row = desc["files"][role]
        return path.parent / row["path"], row["sha256"]

    writer = Writer.attach(lines, weights=ref("weights"), literals=ref("literals"))
    if desc["execution"] == "incremental":
        writer = Incremental(writer, table)
    elif desc["execution"] != "ordinary":
        raise ValueError("Missing writer implementation")
    unit = Volumes(writer, fast, joint)
    return fast, unit, {"binding": expected, "execution": desc["execution"], "scope": desc["scope"]}


def annotate(actions, n):
    """A witness is one possible address, not a unique attribution."""
    details = []
    cursor = 0
    for act in actions:
        sources = []
        a, b = act.start, act.start + act.width
        if act.kind == "copy":
            for name, offset, limit in (("page", 0, n), ("separator", n, n + 2), ("question", n + 2, b)):
                start, end = max(offset, a), min(limit, b)
                if end > start:
                    sources.append(dict(field=name, begin=start - offset, end=end - offset))
        elif act.kind == "literal":
            sources.append(dict(field="palette", begin=a, end=b))
        details.append(
            dict(
                kind=act.kind,
                start=cursor,
                end=cursor + act.width,
                addresses=act.alternatives,
                probability=act.mass,
                witness=sources,
            )
        )
        cursor += act.width
    return details


class Study(room.Workspace):
    """Same single-client state as the reading room, with explicit book actions."""

    def __init__(self, model, digest, *, kind, collection=None, bundle=None):
        super().__init__(model, digest, kind=kind)
        self.joint = lexicon()[1]
        self.selector, self.books, binding = attach(model, self.joint, bundle=bundle)
        self.collection = collection
        self.long_rule = None
        self.lookup = (
            Library(self.selector, collection, model=self.selector.reader)
            if collection is not None
            else None
        )
        n = sum(p.numel() for p in self.selector.head.parameters())
        inventory = model.inventory()
        total = inventory["parameters"] + n
        additions = {"titles": n}
        if self.books is not None:
            counts = self.books.counts(shared=model)
            additions.update(writer=counts["roles"]["writer"], literal_pixels=counts["literal_pixels"])
            total = counts["total"]
            if total != inventory["parameters"] + n + additions["writer"]:
                raise ValueError("Invalid shared inventory")
        self.info.update(
            base_parameters=inventory["parameters"],
            parameters=total,
            additions=additions,
            catalogue=self.lookup is not None,
            composition=binding,
        )

    @classmethod
    def load(
        cls,
        kind,
        manifest,
        digest,
        *,
        device="cpu",
        catalogue=False,
        bundle=None,
        point=False,
        long_rule=None,
    ):
        if long_rule is not None and (kind != "phrase" or long_rule not in ("overlap", "raw")):
            raise ValueError("Unknown long-page implementation")
        model = reader(kind, manifest, digest, device, point=point)
        instance = cls(model, digest, kind=kind, bundle=bundle)
        instance.long_rule = long_rule
        instance.info.update(long_rule=long_rule, point=point)
        instance.stock = None
        if catalogue:
            if catalogue not in (True, "training", "interactive"):
                raise ValueError("Unknown catalogue edition")
            stock = library(expand=catalogue == "interactive")
            try:
                available = Shelf(instance.joint, stock)
                instance.lookup = Library(instance.selector, available, model=instance.selector.reader)
                instance.info.update(
                    catalogue=True,
                    index=stock.identity,
                    edition="interactive" if catalogue == "interactive" else "training",
                )
                instance.collection = available
                instance.stock = stock
            except BaseException:
                stock.close()
                raise
        return instance

    def close(self):
        with self.lock:
            self.state = None
            stock = getattr(self, "stock", None)
            if stock is not None:
                stock.close()
                self.stock = None
                self.lookup = None
                self.collection = None
                self.info["catalogue"] = False

    def _ink(self, value):
        source = material(self.joint, value)
        if isinstance(source, bytes):
            page = self.model.open(source)
            return page.slice(0, len(page)).strip_labels()
        return self.model.language.prepare(source).working.visual.strip_labels()

    def _present(self, page, t, changes, view=None, **result):
        if not 0 < len(page) <= room.MAX_SIGNS:
            raise ValueError("Supply a visible page of up to 8192 marks")
        elapsed = perf_counter() - t
        if view is None:
            view = Display(self.joint)
        visible = page.slice(0, len(page))
        source = page.slice(0, len(page), original=True)
        view.add("page", visible)
        if source.fingerprint != visible.fingerprint:
            view.add("observed", source)
        if hasattr(page.native, "field"):
            boxes = page.native.field.region(0, len(page))
        else:
            boxes = page.native.slice(0, len(page))["locations"]
        revision = token_hex(16)
        report = view.seal(
            status="ok",
            model=self.info.copy(),
            revision=revision,
            camera=page.camera,
            seconds=elapsed,
            changes=sorted(changes),
            boxes=boxes,
            **result,
        )
        self.state = room.State(page, changes, revision)
        return report

    def _visit(self, req, t):
        room.check(req, "question")
        if self.lookup is None:
            raise ValueError("This installation has no local catalogue")
        question = self._ink(req["question"])
        selected = self.lookup.visit(question)
        view = Display(self.joint)
        query = selected.reference
        view.add("question", question)
        view.add("title", query.title)
        if selected.entry is None:
            result = view.seal(
                status="no_page", selection=query.record(), revision=None, seconds=perf_counter() - t
            )
            self.state = None
            return result
        entry = selected.entry
        page = self.model.open(entry.page)
        if page.slice(0, len(page), original=True).strip_labels() != entry.page.strip_labels():
            raise ValueError("Opening an article changed its source rectangles")
        return self._present(page, t, {}, view, selection=query.record(), article=entry.identity)

    def _respond(self, req, t):
        op = req["op"]
        if op == "find":
            room.check(req, "question")
        else:
            room.check(req, "question", "window")
        q = self._ink(req["question"])
        if not 0 < len(q) <= 960:
            raise ValueError("Use a question of one to 960 signs")
        active = self.state.page
        view = Display(self.joint)
        extra = {}
        if op == "find":
            if self.long_rule is not None and len(q) + len(active) > 960:
                from .extended_reading import ask

                r = ask(active, q, method=self.long_rule)
            elif self.info["kind"] == "phrase" and len(q) + len(active) > 960:
                r = dict(status="field_limit", stop=None)
                extra.update(marks=len(q) + len(active), limit=960)
            else:
                r = active.ask(q)
            seconds = perf_counter() - t
            for k in ("start", "end", "locations", "probability", "word", "method", "windows"):
                if k in r:
                    extra[k] = r[k]
            if r["status"] == "ok":
                view.add("evidence", r["original"])
                view.add("answer", r["visual"])
            status, stop = r["status"], r["stop"]
        else:
            a, b = req.get("window", [0, len(active)])
            room.index(a, 0, len(active))
            room.index(b, a + 1, len(active) + 1)
            extra["window"] = [a, b]
            if op == "compose":
                if self.books is None:
                    raise ValueError("No illustrated writing weights loaded")
                page = active.slice(a, b)
                reply = self.books.writing(page, q)
                seconds = perf_counter() - t
                status, stop = "ok" if reply.stop == "eos" else "incomplete", reply.stop
                view.add("answer", reply.ink)
                extra["steps"] = annotate(reply.actions, b - a)
            elif op == "generate":
                raw = active.write(q, start=a, end=b, maximum=128, pictures_only=True)
                seconds = perf_counter() - t
                status, stop = raw.status, None
                if raw.reply is not None:
                    view.add("answer", raw.visual)
                    stop = raw.reply.stop
            else:
                raise ValueError("Unknown writing operation")
        view.add("question", q)
        return view.seal(
            status=status, stop=stop, seconds=seconds, revision=self.state.revision, **extra
        )

    @torch.inference_mode()
    def submit(self, req):
        if not isinstance(req, dict) or not isinstance(req.get("op"), str):
            raise ValueError("Choose an operation")
        op = req["op"]
        if op not in ("load", "lookup", "view", "revise", "find", "compose", "generate"):
            return super().submit(req)
        with self.lock:
            start = perf_counter()
            if op in ("load", "lookup"):
                if "revision" in req and (self.state is None or req["revision"] != self.state.revision):
                    raise ValueError("This page has changed")
                if op == "lookup":
                    return self._visit(req, start)
                room.check(req, "source")
                source = material(self.joint, req["source"])
                return self._present(self.model.open(source), start, {})
            if self.state is None or req.get("revision") != self.state.revision:
                raise ValueError("Reopen the page before using this action")
            if op == "view":
                room.check(req)
                return self._present(self.state.page, start, self.state.edits)
            if op == "revise":
                room.check(req, "at", "put")
                before = self.state
                i = room.index(req["at"], 0, len(before.page))
                updates = before.edits.copy()
                mark = None
                if req["put"] is None:
                    updates.pop(i, None)
                else:
                    patch = self._ink(req["put"])
                    if len(patch) != 1:
                        raise ValueError("Supply exactly one mark")
                    mark = patch.cells[0]
                    updates[i] = mark.digest
                if len(updates) > room.MAX_MARKS:
                    raise ValueError("At most 64 changed positions")
                return self._present(before.page.replace(i, mark), start, updates)
            return self._respond(req, start)
