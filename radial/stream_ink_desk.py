"""A stateless, pixel-first writing desk on the existing local Studio service.

The operator selects a finite catalogue at startup. Requests carry a model
fingerprint, visual fields and, optionally, the earlier grouped marks. No file
name, saved conversation or client-supplied transcription enters the pen.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import os
import re

from equisymbol.continuation import History
from equisymbol.writer import load
from equisymbol.quotation import attach
from . import stream_library_desk as library
from .stream_folio import Folio
from .stream_ink_sheet import unpack


WEIGHTS = "3f138e835b35974b4385f27bc71445dbdd387a15bee3530d75c862a552ff7409"
ROOT = library.LOCAL / "redraw"
MAX_CELLS = 4096


@dataclass(frozen=True)
class Profile:
    name: str
    path: Path
    weights: str
    projection: Path | None = None
    overlay: Path | None = None
    patch: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,39}", self.name):
            raise ValueError("Writer names use letters, numbers, minus and underscore")
        if (self.overlay is None) != (self.patch is None):
            raise ValueError("Bind the address update and its fingerprint together")
        pins = [self.weights] if self.patch is None else [self.weights, self.patch]
        if not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in pins):
            raise ValueError("Use the complete SHA-256 of each set of weights")

    def describe(self):
        out = dict(
            name=self.name,
            weights=self.weights,
            patch=self.patch,
            projection=self.projection is not None,
        )
        return dict(out, id=sha256(json.dumps(out, sort_keys=True).encode()).hexdigest())

    def open(self, layer):
        pipe = load(self.path, self.weights, projection=self.projection, layer=layer)
        if self.patch is not None:
            attach(pipe, self.overlay, self.patch)
        return pipe


def catalogue(file):
    base = Profile("Address", ROOT / "writer.safetensors", WEIGHTS, ROOT / "projection.safetensors")
    if file is None:
        return [base]
    path = Path(file).expanduser().resolve(strict=True)
    cfg = json.loads(path.read_text())
    if not isinstance(cfg, list) or not 1 <= len(cfg) <= 32:
        raise ValueError("Supply a list of named checkpoints")
    options = []
    for settings in cfg:
        if settings == "Address":
            options.append(base)
            continue
        if not isinstance(settings, dict) or settings.get("name") == "Address":
            raise ValueError("Choose a distinct writer name")
        for key in ("path", "projection", "overlay"):
            if key in settings and settings[key] is not None:
                settings[key] = (path.parent / Path(settings[key]).expanduser()).resolve(strict=True)
        options.append(Profile(**settings))
    return options


def stored(past):
    # History.files is also the offline CLI exchange format. Recheck all
    # bytes and the event boundaries on every round trip, without a temp file.
    if not isinstance(past, dict) or set(past) != {"manifest", "ink"}:
        raise ValueError("Include the event manifest and image sheet")
    manifest = past["manifest"]
    if not isinstance(manifest, dict) or not isinstance(manifest.get("events"), list):
        raise ValueError("Missing event boundaries")
    raw = b"" if past["ink"] is None else library.decode(past["ink"])
    if len(raw) > library.MAX_SHEET:
        raise ValueError("Use a smaller image sheet")
    value = History(unpack(raw) if raw else Folio(()), tuple(manifest["events"]))
    if sum(g.width * g.height for g in value.visual.cells) > library.MAX_PIXELS * 2:
        raise ValueError("Split the visual history")
    exact = value.files()
    if (
        raw != exact.get("history.html", b"")
        or json.dumps(manifest, sort_keys=True).encode() != exact["history.json"]
    ):
        raise ValueError("The grouped history or its image bytes changed")
    return value


def transmitted(past):
    if sum(g.width * g.height for g in past.visual.cells) > library.MAX_PIXELS * 2:
        return None
    try:
        files = past.files()
    except ValueError:
        return None
    ink = files.get("history.html", b"")
    if len(ink) > library.MAX_SHEET:
        return None
    return dict(manifest=json.loads(files["history.json"]), ink=library.encode(ink) if ink else None)


def feedback(pipe, request):
    if "history" not in request:
        if "edits" in request or "through" in request:
            raise ValueError("Load a strip before editing")
        return History()
    previous = stored(request["history"])
    prior = previous.through(request.get("through", len(previous.events)))
    edits = request.get("edits", [])
    if not isinstance(edits, list) or len(edits) > 64:
        raise ValueError("Change up to 64 marks at once")
    changed = set()
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"at", "put"}:
            raise ValueError("Give a cell and a replacement")
        at, part = edit["at"], edit["put"]
        if (
            not isinstance(at, int)
            or isinstance(at, bool)
            or at in changed
            or not 0 <= at < len(prior.visual)
        ):
            raise ValueError("Select a distinct cell in the retained prefix")
        if not isinstance(part, dict) or set(part) not in ({"mark"}, {"text"}):
            raise ValueError("Replace a picture with one typed cell or an image")
        field = pipe.prepare(library.part(part))
        if len(field) != 1:
            raise ValueError("Choose one glyph for the replacement")
        prior = prior.replace(at, field.working.cells[0])
        if sum(g.width * g.height for g in prior.visual.cells) > library.MAX_PIXELS * 2:
            raise ValueError("Choose a smaller replacement")
        changed.add(at)
    return prior


class Studio:
    def __init__(self, profiles, layer):
        self.options = {p.describe()["id"]: p for p in profiles}
        if not self.options or len({p.name for p in profiles}) != len(profiles):
            raise ValueError("Supply distinct writer names")
        self.layer = layer
        self.loaded = None
        self.pipe = None

    def choose(self, key):
        if not isinstance(key, str) or key not in self.options:
            raise ValueError("This writer has changed. Reload the model list.")
        if key != self.loaded:
            self.loaded = None
            self.pipe = None
            candidate = self.options[key].open(self.layer)
            self.pipe = candidate
            self.loaded = key
        return self.pipe

    def request(self, obj):
        if not isinstance(obj, dict) or obj.get("op") != "inkwriter":
            raise ValueError("Expected a visual writing request")
        common = {"op", "method", "bundle"}
        if obj.get("method") == "catalogue" and not set(obj) - common:
            return dict(event="inkwriters", profiles=[p.describe() for p in self.options.values()])
        if obj.get("method") == "strip" and set(obj) - common == {"history"}:
            prefix = stored(obj["history"])
            return dict(
                event="inkstrip",
                prior=dict(events=prefix.events, **library.display(prefix.visual, save=False)),
            )
        if obj.get("method") != "write" or set(obj) - common - {
            "model",
            "question",
            "source",
            "limit",
            "anonymous",
            "through",
            "edits",
            "history",
        }:
            raise ValueError("Unexpected writing arguments")
        start = perf_counter()
        anon, limit = obj.get("anonymous", False), obj.get("limit", 64)
        if (
            not isinstance(anon, bool)
            or not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 192
        ):
            raise ValueError("Allow between one and 192 writing decisions")
        pipe = self.choose(obj.get("model"))
        profile = self.options[self.loaded]
        loaded = perf_counter() - start
        qviews, views = [], []
        q = library.stage(pipe, obj.get("question"), qviews)
        p = library.stage(pipe, obj["source"], views) if obj.get("source") is not None else None
        if len(q) + (len(p) + 2 if p is not None else 0) + 4 > MAX_CELLS:
            raise ValueError("Shorten the question or passage")
        prior = feedback(pipe, obj)
        t = perf_counter()
        outcome = pipe.write(q, p, history=prior, maximum=limit, pictures_only=anon)
        elapsed = perf_counter() - t
        reply = outcome.reply
        if reply is None:
            raise ValueError("This input exceeds the writer's capacity")
        if (
            reply.trace["weights"] != profile.weights
            or getattr(pipe.writer, "address_digest", None) != profile.patch
        ):
            raise ArithmeticError("Wrong writer")
        if anon != (reply.trace["readback"] == "none"):
            raise ArithmeticError("Changed reading mode")
        block = History.from_reply(reply)
        # The continuation may be inspectable even when their union exceeds the
        # CLI history limit. Preserve that suffix and state the limit.
        fits = len(prior.visual) + len(block.visual) <= 4096
        joined = prior.extend(reply) if fits else None
        exchange = transmitted(joined) if fits else None
        report = library.emitted(outcome, speak=not anon)
        result = dict(
            event="inkwriter",
            profile=profile.describe(),
            parameters=pipe.writer.parameters,
            question=library.field(q, qviews, speak=not anon),
            source=None if p is None else library.field(p, views, speak=not anon),
            prior=dict(events=prior.events, **library.display(prior.visual, save=False)),
            history=exchange,
            suffix=block.events,
            decisions=reply.trace["events"],
            renderer=reply.trace["renderer"],
            readback=reply.trace["readback"],
            feedback=reply.trace["feedback"],
            anonymous=anon,
            **report,
        )
        result["timing"] = dict(restore=loaded, write=elapsed, total=perf_counter() - start)
        return result


class Desk(library.Extended):
    @cached_property
    def ink_writer(self):
        return Studio(catalogue(os.environ.get("EQUISYMBOL_INK_WRITERS")), self.bench.pipe.layer)

    def handle(self, obj, send):
        if obj.get("op") != "inkwriter":
            return super().handle(obj, send)
        with self.agent.guard:
            import orjson

            out = self.ink_writer.request(obj)
            send(orjson.loads(orjson.dumps(out, option=orjson.OPT_SERIALIZE_NUMPY)))


def install():
    library.install()
    base = library.current.base
    for ext, mime in ((".html", "text/html"), (".css", "text/css"), (".js", "text/javascript")):
        url = "/writer" + ("" if ext == ".html" else ext)
        base.UI[url] = (mime + "; charset=utf-8", base.FOLDER / ("writer" + ext))
    base.Desk = Desk


if __name__ == "__main__":
    install()
    library.current.base.main()
