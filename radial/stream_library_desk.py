"""Local visual workbench. The browser owns the composition and changes.

A request is a complete value. No remote model, per-user memory or saved
conversation participates. The historical page stays in the training collection.
"""

from __future__ import annotations

from base64 import b64decode, b64encode
from functools import cached_property
from hashlib import sha256
from time import perf_counter

from equisymbol.feedback import readback
from equisymbol.library import Dictionary
from equisymbol.lines import Decision
from equisymbol.pipeline import Pipeline
from equisymbol.scene import Edit
from equisymbol.vision import VisualInput

from .ilm.language import Lens
from .ilm.paper import photo
from .ilm.tokens import ROOT, Pieces, lexicon
from .stream_folio import Glyph, png
from .stream_ink_sheet import sheet, unpack
from . import stream_passage as current

INDEX = (
    ROOT / "models/glyph-stream/lines/press-f32.safetensors",
    "8be5dc237eea94e1f040bf3145e1d69a87fc3899a59433844cd68e88d3a00854",
)
LOCAL = ROOT / ".local/stream-v1/ilm"
MAX_CELLS = 4096
MAX_PIXELS = 4_000_000
MAX_SHEET = 4_000_000
SIDE = 48
COLUMNS = 32


def encode(data):
    return b64encode(data).decode("ascii")


def decode(data):
    if not isinstance(data, str) or not data or len(data) > 14_000_000:
        raise ValueError("Select a smaller photograph or saved stream")
    return b64decode(data, validate=True)


def part(obj):
    if not isinstance(obj, dict) or len(obj) != 1:
        raise ValueError("Select one kind of input")
    kind, value = next(iter(obj.items()))
    if kind == "text":
        if not isinstance(value, str) or not 0 < len(value) <= MAX_CELLS:
            raise ValueError("Type a nonempty question or passage")
        return value
    if kind == "tokens" and isinstance(value, list):
        return Pieces.native(value)
    if kind in ("image", "mark"):
        # Give the model the whole view for pages. An explicit unknown glyph
        # occupies one site and keeps its original colour and aspect ratio.
        from PIL import Image
        from io import BytesIO

        with Image.open(BytesIO(decode(value))) as im:
            if im.width * im.height > MAX_PIXELS or im.format not in ("PNG", "JPEG", "WEBP"):
                raise ValueError("Choose a PNG, JPEG or WebP of at most four megapixels")
            view = photo(im)
        return view if kind == "image" else Glyph.from_image(view)
    if kind == "ink":
        return unpack(decode(value))
    raise ValueError("Use text, token IDs, a photograph, a glyph or a saved stream")


def bound(s):
    if len(s) > MAX_CELLS or sum(g.width * g.height for g in s.original.cells) > MAX_PIXELS * 2:
        raise ValueError("Use a shorter visual field")
    return s


def stage(pipe, obj, pages=None):
    if not isinstance(obj, dict) or set(obj) - {"parts", "edits", "from"}:
        raise ValueError("Expected a visual field")
    parts = obj.get("parts")
    if not isinstance(parts, list) or not 1 <= len(parts) <= 16:
        raise ValueError("Use one to sixteen inputs")
    # Apply limits before joining several fields. Do not infer a missing box.
    measured = []
    pixels = 0
    for item in parts:
        value = part(item)
        if "image" in item:
            pixels += value.width * value.height
            if pixels > MAX_PIXELS * 2:
                raise ValueError("Use at most eight megapixels per field")
        s = bound(pipe.prepare(value))
        if "image" in item and pages is not None:
            digest = sha256(value.tobytes()).hexdigest()
            cuts = []
            start = sum(map(len, measured))
            for chunk in s.original.doc.index:
                if chunk.get("mode") != "lines":
                    continue
                if value.size != tuple(chunk["size"]) or digest != chunk["source"]:
                    raise ValueError("Optical geometry belongs to a different source")
                for offset, box in enumerate(chunk["boxes"]):
                    j = chunk["start"] + offset
                    if Glyph.from_image(value.crop(box)) != s.original.cells[j]:
                        raise ValueError("Detector box does not reconstruct its glyph")
                    cuts.append([start + j, *box])
            if cuts:
                preview = value.copy()
                preview.thumbnail((1280, 960))
                pages.append(
                    dict(size=value.size, source=digest, boxes=cuts, image=encode(png(preview)))
                )
        if sum(map(len, measured)) + len(s) > MAX_CELLS:
            raise ValueError("Too many visual cells")
        measured.append(s)
    scene = bound(pipe.prepare(*measured))
    edits = obj.get("edits", [])
    if not isinstance(edits, list) or len(edits) > 256:
        raise ValueError("Use at most 256 changes")
    if edits and obj.get("from") != scene.original.fingerprint:
        raise ValueError("The measured stream has changed. Inspect again before editing.")
    used = set()
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"at", "put"}:
            raise ValueError("Select an address and a new mark")
        pos, put = edit["at"], edit["put"]
        if not isinstance(pos, int) or isinstance(pos, bool) or not 0 <= pos < len(scene) or pos in used:
            raise ValueError("Use a different valid address for each change")
        used.add(pos)
        if put == "original":
            scene = scene.observe_again(pos)
            continue
        if not isinstance(put, dict) or set(put) not in ({"mark"}, {"text"}):
            raise ValueError("Replace with one glyph")
        cell = pipe.prepare(part(put))
        if len(cell) != 1:
            raise ValueError("Select a single replacement")
        scene = scene.replace(pos, cell.working.cells[0])
    return scene


def display(visual, *, save=True):
    """A sheet is lossless. The atlas is only a view."""
    n = len(visual)
    data = dict(
        count=n,
        fingerprint=visual.fingerprint,
        columns=min(n, COLUMNS),
        side=SIDE,
        atlas=None,
        file=None,
    )
    if n:
        data["atlas"] = encode(png(visual.canvas(columns=COLUMNS, side=SIDE)))
        if save and n <= MAX_CELLS and sum(c.width * c.height for c in visual.cells) <= MAX_PIXELS * 2:
            try:
                body = sheet(visual)
            except ValueError:
                body = b""
            if 0 < len(body) <= MAX_SHEET:
                if unpack(body) != visual:
                    raise ValueError("Export changed the stream")
                data["file"] = encode(body)
    return data


def labels(cells):
    visible = tuple(lexicon().known(g) for g in cells)
    return dict(
        letters=visible, tokens=Lens(visible).tokens() if visible and None not in visible else None
    )


def measurement(h):
    edited = isinstance(h, Edit)
    if edited:
        h = h.measured
    if not isinstance(h, Decision):
        return dict(edited=edited)
    return dict(
        edited=edited,
        matched=h.slot is not None,
        uncertain=h.uncertain,
        code=list(h.digits),
        errors=h.errors,
    )


def field(s, pages, *, speak=True):
    original = s.original.visual
    view = s.working.visual
    result = dict(
        pages=pages,
        original=display(original) if original != view else None,
        working=display(view),
        changed=[j for j, (a, b) in enumerate(zip(original.cells, view.cells, strict=True)) if a != b],
        sites=[measurement(h) for h in s.hits],
    )
    if speak:
        result.update(labels(view.cells))
    return result


def latent(pipe, q, p, indices):
    if not isinstance(indices, list) or not 1 <= len(indices) <= 16:
        raise ValueError("Select up to sixteen hidden addresses")
    result = pipe.inspect(q, p, indices, reveal=True)

    def data(field):
        return field.values.detach().cpu().float().tolist()

    return dict(
        indices=list(result.prediction.positions),
        prediction=data(result.prediction),
        erased=data(result.erased),
        diagnostic=data(result.reference),
        windows=result.windows,
        coverage=result.coverage,
    )


def emitted(r, *, speak=True):
    result = dict(status=r.status)
    if r.visit:
        ref = r.visit.query.visit.reference
        result["selection"] = dict(
            start=ref.address.left,
            stop=ref.address.right,
            subject=display(r.visit.subject),
            confidence=ref.probability,
            second=ref.second,
            packet=ref.copy.packet.hex(),
        )
        if r.source:
            page = r.source.original.visual
            # The whole page is identified by the digest. The response carries
            # only the exact cells actually emitted by the writer.
            result["document"] = dict(cells=len(page), digest=page.fingerprint)
    if r.reply is None:
        return result
    output = display(r.visual)
    if speak:
        lens = r.spelling()
        output.update(letters=lens.cells, tokens=lens.tokens() if len(lens.cells) else None)
        if isinstance(r.reply.trace, dict) and r.reply.trace.get("reading") is not None:
            output["interpretation"] = readback(r.reply, minimum=0)
    output.update(
        stop=r.reply.stop,
        packet=None if r.reply.copy is None else r.reply.copy.packet.hex(),
        origins=[dict(c.record(), where=r.locate(i)) for i, c in enumerate(r.citations)],
    )
    result["answer"] = output
    if r.visual != r.evidence:
        result["before"] = display(r.evidence)
    return result


class Workbench:
    def __init__(self, pipe):
        self.pipe = pipe

    @classmethod
    def local(cls):
        idx = INDEX if INDEX[0].is_file() else None
        return cls(
            Pipeline(
                layer=VisualInput(index=idx),
                pages=Dictionary(LOCAL / "collection"),
                writer=LOCAL / "redraw",
            )
        )

    def request(self, obj):
        if not isinstance(obj, dict) or set(obj) - {
            "op",
            "bundle",
            "method",
            "question",
            "source",
            "sites",
            "anonymous",
            "limit",
        }:
            raise ValueError("Unexpected workbench fields")
        method = obj.get("method")
        if method not in ("prepare", "read", "write", "consult", "predict"):
            raise ValueError("Choose a method")
        anonymous = obj.get("anonymous", False)
        limit = obj.get("limit", 96)
        if (
            not isinstance(anonymous, bool)
            or not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 128
        ):
            raise ValueError("Choose from 1 to 128 actions")
        start = perf_counter()
        question_pages, passage_pages = [], []
        q = stage(self.pipe, obj.get("question"), question_pages)
        p = stage(self.pipe, obj["source"], passage_pages) if obj.get("source") is not None else None
        if p is None and method in ("read", "predict"):
            raise ValueError("Provide a source passage")
        if p is not None and method == "consult":
            raise ValueError("The collection receives only a question")
        output = dict(
            event="workbench",
            method=method,
            anonymous=anonymous,
            page_reader=self.pipe.layer.weights[1],
            question=field(q, question_pages, speak=not anonymous),
            source=None if p is None else field(p, passage_pages, speak=not anonymous),
        )
        if method == "predict":
            output.update(prediction=latent(self.pipe, q, p, obj.get("sites")))
        elif method != "prepare":
            if method == "read":
                response = self.pipe.read(q, p)
            elif method == "consult":
                response = self.pipe.consult(q, maximum=limit, pictures_only=anonymous)
            else:
                response = self.pipe.write(q, p, maximum=limit, pictures_only=anonymous)
            output.update(emitted(response, speak=not anonymous))
        output["seconds"] = perf_counter() - start
        return output


class Extended(current.ReadingDesk):
    @cached_property
    def bench(self):
        return Workbench.local()

    def handle(self, obj, send):
        if obj.get("op") != "workbench":
            return super().handle(obj, send)
        with self.agent.guard:
            import orjson

            value = self.bench.request(obj)
            # Some protected address components are numpy integers.
            send(orjson.loads(orjson.dumps(value, option=orjson.OPT_SERIALIZE_NUMPY)))


def install():
    current.install()
    base = current.base
    for ext, mime in ((".html", "text/html"), (".css", "text/css"), (".js", "text/javascript")):
        path = "/library" + ("" if ext == ".html" else ext)
        base.UI[path] = (mime + "; charset=utf-8", base.FOLDER / ("library" + ext))
    base.Desk = Extended


if __name__ == "__main__":
    install()
    current.base.main()
