"""A single in-memory page for reading, changing and drawing directly from marks.

All untrusted files are supplied as bytes. No filenames, directory names, asset
selectors or model options come from the caller. A workspace belongs to one
client. A successful new open, edit or close invalidates the old revision.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from secrets import token_hex
from threading import Lock
from time import perf_counter

from PIL import Image
import torch
from radial.ilm.tokens import Pieces
from radial.stream_folio import Folio, Glyph, png
from radial import stream_symbols as codes
from . import field

MAX_INPUT = 24 << 20
MAX_SIGNS = 8192
MAX_MARKS = 64
MAX_FILES = 48 << 20


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def received(value, limit=MAX_INPUT):
    if not isinstance(value, str) or not 0 < len(value) <= 4 * ((limit + 2) // 3):
        raise ValueError("Supply a small, nonempty binary input")
    raw = base64.b64decode(value, validate=True)
    if not 0 < len(raw) <= limit:
        raise ValueError("File size outside limits")
    return raw


def photograph(payload, pixels):
    raw = received(payload)
    with Image.open(BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as im:
        if im.width * im.height > pixels or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Supply one still picture within the pixel limit")
        if im.getexif().get(274, 1) != 1:
            raise ValueError("Apply rotation before sending this picture")
    with Image.open(BytesIO(raw)) as check:
        check.verify()
    return raw


def index(k, lower, upper):
    if not isinstance(k, int) or isinstance(k, bool) or not lower <= k < upper:
        raise ValueError("This address is not in the current window")
    return k


def part(item):
    if not isinstance(item, dict) or len(item) != 1:
        raise ValueError("Supply one representation")
    kind, value = next(iter(item.items()))
    if kind == "text" and isinstance(value, str) and 0 < len(value) <= MAX_SIGNS:
        return value
    if kind == "image":
        return photograph(value, 32_000_000)
    if kind == "mark":
        with Image.open(BytesIO(photograph(value, 1_048_576))) as im:
            return Glyph.from_image(im)
    if kind == "tokens" and isinstance(value, list) and 1 <= len(value) <= MAX_SIGNS:
        if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in value):
            raise ValueError("Expected non-negative native token IDs")
        return Pieces.native(value)
    if kind == "walsh":
        stream = codes.decode(received(value, codes.CAP * codes.BYTES))
        if not 0 < len(stream.ids) <= MAX_SIGNS:
            raise ValueError("Use a shorter Walsh stream")
        return Pieces.native(list(stream.ids))
    if kind == "frames" and isinstance(value, list) and 1 <= len(value) <= 64:
        if any(not isinstance(s, str) for s in value) or sum(map(len, value)) > 32 << 20:
            raise ValueError("Use at most 24 MiB of stream frames")
        decoded = []
        count = 0
        volume = 0
        for v in value:
            raw = photograph(v, 16_777_216)
            with Image.open(BytesIO(raw)) as im:
                volume += im.width * im.height
                if volume > 32_000_000:
                    raise ValueError("The stream exceeds 32 megapixels")
            marks = Folio.read(raw)
            count += len(marks)
            if count > MAX_SIGNS:
                raise ValueError("Use a shorter stream")
            decoded.extend(marks.cells)
        return Folio(tuple(decoded))
    raise ValueError("Use text, token IDs, a Walsh packet, a photograph, a mark or glyph frames")


def seal(archive):
    if sum(len(v) for v in archive.files.values()) > MAX_FILES:
        raise ValueError("Select a smaller picture or a shorter passage")
    return {k: dict(data=encoded(b), sha256=sha256(b).hexdigest()) for k, b in archive.files.items()}


def check(req, *keys):
    if set(req) - {"op", "revision", *keys}:
        raise ValueError("Unexpected request field")


def open_model(path, expected, *, device="cpu"):
    path = Path(path)
    spec = path.read_bytes()
    if not expected or sha256(spec).hexdigest() != expected:
        raise ValueError("Model fingerprint mismatch")
    kind = json.loads(spec)["format"]
    if kind == "equisymbol.phrase.v1":
        from .phrase_system import System
    elif kind == "one-field/1":
        from .field_system import OneField as System
    else:
        raise ValueError("Unrecognized visual model")
    net = System.load(path, expected, device=device)
    return Workspace(net, expected, kind=kind)


@dataclass(frozen=True)
class State:
    page: object
    edits: dict
    revision: str


class Workspace:
    """Reuse visual work on one source. The weights and the observed cuts are immutable."""

    def __init__(self, model, digest, *, kind):
        self.model = model
        self.state = None
        self.lock = Lock()
        self.info = dict(
            can_fill=callable(getattr(model.language, "complete", None)),
            digest=digest,
            kind=kind,
            parameters=model.inventory()["parameters"],
            device=str(model.device),
        )

    def _update(self, page, edits, since):
        end = perf_counter()
        if not 0 < len(page) <= MAX_SIGNS:
            raise ValueError("Unable to read a page with 1 to 8192 marks")
        store = field.Pages()
        parts = field.parts(page, store)
        result = dict(
            camera=page.camera,
            layout_logit=page.logit,
            seconds=end - since,
            length=len(page),
            page=parts,
            files=seal(store),
            changes=sorted(edits),
            revision=token_hex(16),
            model=self.info.copy(),
        )
        self.state = State(page, edits, result["revision"])
        return result

    def _edit(self, req):
        check(req, "edits")
        edits = req.get("edits")
        if not isinstance(edits, list) or not 0 < len(edits) <= MAX_MARKS:
            raise ValueError("Change one to 64 positions at once")
        start = perf_counter()
        page = self.state.page
        revised = self.state.edits.copy()
        used = set()
        for edit in edits:
            if not isinstance(edit, dict) or set(edit) != {"at", "put"}:
                raise ValueError("Specify a position and a mark or restore it with null")
            pos = index(edit["at"], 0, len(page))
            if pos in used:
                raise ValueError("Repeated position")
            used.add(pos)
            value = edit["put"]
            if value is None:
                revised.pop(pos, None)
                mark = None
            else:
                if not isinstance(value, dict) or set(value) not in ({"text"}, {"mark"}):
                    raise ValueError("Insert a picture or a single typed shape")
                mark = part(value)
                if isinstance(mark, str):
                    drawn = self.model.language.prepare(mark).working.visual.cells
                    if len(drawn) != 1:
                        raise ValueError("One shape per position")
                    mark = drawn[0]
                revised[pos] = mark.digest
                if len(revised) > MAX_MARKS:
                    raise ValueError("Keep at most 64 edits per page")
            page = page.replace(pos, mark)
        return self._update(page, revised, start)

    def _question(self, req):
        q = part(req.get("question"))
        if isinstance(q, bytes):
            observed = self.model.open(q)
            if not 0 < len(observed) <= 960:
                raise ValueError("Use a question of 1 to 960 signs")
            return observed.slice(0, len(observed))
        return q

    def _answer(self, req):
        page, op = self.state.page, req["op"]
        screen = req.get("pictures_only", False)
        if not isinstance(screen, bool):
            raise ValueError("Choose pictures alone or with optional spelling")
        start = perf_counter()
        store = field.Pages()
        if op == "read":
            check(req, "question", "pictures_only")
            raw = page.ask(self._question(req))
            seconds = perf_counter() - start
            reply = field.quote(raw, store, "reply", not screen, True)
        else:
            a, b = req.get("window", [0, len(page)])
            index(a, 0, len(page))
            index(b, a + 1, len(page) + 1)
            if op == "fill":
                if not self.info["can_fill"]:
                    raise ValueError("The loaded model has no masked drawing head")
                check(req, "window", "sites", "pictures_only")
                sites = req.get("sites")
                if not isinstance(sites, list) or not 1 <= len(sites) <= 64:
                    raise ValueError("Specify one to 64 positions to redraw")
                offsets = tuple(index(i, a, b) - a for i in sites)
                if len(set(offsets)) != len(offsets):
                    raise ValueError("A position cannot be redrawn twice")
                raw = page.complete(offsets, start=a, end=b, pictures_only=True)
                seconds = perf_counter() - start
                reply = dict(
                    status="ok",
                    sites=sites,
                    window=[a, b],
                    answer=store.add("marks", raw.visual),
                    filled=store.add("filled", raw.filled),
                )
                if not screen:
                    reply["spelling"] = store.tokens(
                        "marks", field.spelling({"visual": raw.visual}), True
                    )
            else:
                check(req, "question", "window", "maximum", "pictures_only")
                cap = index(req.get("maximum", 96), 1, 257)
                raw = page.write(self._question(req), start=a, end=b, maximum=cap, pictures_only=True)
                seconds = perf_counter() - start
                reply = field.generate(raw, store, "reply", not screen, True)
                reply["window"] = [a, b]
        return dict(reply=reply, seconds=seconds, files=seal(store), revision=self.state.revision)

    @torch.inference_mode()
    def submit(self, req):
        if not isinstance(req, dict) or not isinstance(req.get("op"), str):
            raise ValueError("Choose a page action")
        with self.lock:
            op = req["op"]
            if op == "open":
                check(req, "source")
                if "revision" in req and (self.state is None or req["revision"] != self.state.revision):
                    raise ValueError("This page has changed")
                start = perf_counter()
                return self._update(self.model.open(part(req["source"])), {}, start)
            if op == "model":
                check(req)
                return self.info.copy()
            if self.state is None or req.get("revision") != self.state.revision:
                raise ValueError("Open this page again before working on it")
            if op == "close":
                check(req)
                self.state = None
                return dict(closed=True)
            if op == "edit":
                return self._edit(req)
            if op == "inspect":
                check(req, "at")
                page = self.state.page
                i = index(req["at"], 0, len(page))
                marks = {}
                for label in ("observed", "working"):
                    g = page.slice(i, i + 1, original=label == "observed").cells[0]
                    marks[label] = dict(
                        digest=g.digest, width=g.width, height=g.height, png=encoded(png(g.original()))
                    )
                return dict(revision=self.state.revision, at=i, **marks)
            if op in {"read", "write", "fill"}:
                return self._answer(req)
            raise ValueError("Unknown page action")
