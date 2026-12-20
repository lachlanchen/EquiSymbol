"""A local alphabet made from one scanned column, without a dictionary or head ID.

The upright photograph is the authoritative source of the response rectangles.
Only the view used for addressing the drawings can change size or order.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import argparse
from radial.stream_folio import png
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from .visual_dialogue import exchange, inline_reading, runtime, reference, network
import json

from PIL import Image, ImageDraw
import torch

from radial.stream_caption import cluster, CaptionReader
from radial.stream_imprint import vertical
from radial.stream_plate import PageReader
from radial.stream_routing import PageGate, BookReader
from radial.stream_folio import Glyph, Folio
from .visual_dialogue import volume, ink, library, inline, prompt, session


ROOT = Path(__file__).resolve().parents[1]
MOUNT = "evidence/stream-v1/book-plates/mount.json"
EXPECTED = "6fa52768f60969fd41ee029c845539cef94f1717a2fd4dd724f59359a6bcaad8"
VIEWS = ("horizontal", "vertical", "spelling", "shift", "rotate")


def horizontal(letters):
    # Retain the true relative heights. A small separator avoids joining strokes.
    if not len(letters):
        return None
    height = max(g.height for g in letters.cells)
    gap = max(1, height // 12)
    result = Image.new(
        "RGB", (sum(g.width + gap for g in letters.cells) - gap, height), "white"
    )
    x = 0
    for g in letters.cells:
        result.paste(g.original().convert("RGB"), (x, (height - g.height) // 2))
        x += g.width + gap
    return result


@dataclass(frozen=True)
class Item:
    original: Glyph
    strip: Glyph | None
    letters: Folio
    reading: str | None = None

    def key(self, view):
        if view == "spelling":
            return volume.strip(self.reading, 360) if self.reading else None
        if self.strip is None:
            return None
        if view != "vertical" and len(self.letters):
            return horizontal(self.letters)
        return self.strip.original().convert("RGB")


def crop(page, cell):
    """Check exact RGBA at the input boundary, including each caption letter."""
    if cell.box is None or page.crop(cell.box).convert("RGBA").tobytes() != cell.rgba:
        raise ValueError("The reading has lost its physical address")


@dataclass(frozen=True)
class Leaf:
    plane: Image.Image
    turns: int
    items: tuple[Item, ...]
    status: str
    recognized: bool

    def __post_init__(self):
        if self.status != "ready":
            if self.items:
                raise ValueError("An incomplete alphabet cannot be used")
            return
        if not 1 <= len(self.items) <= volume.MAX_COUNT or self.turns not in range(4):
            raise ValueError("Invalid historical column")
        for item in self.items:
            crop(self.plane, item.original)
            if item.strip is not None:
                crop(self.plane, item.strip)
            for part in item.letters.cells:
                crop(self.plane, part)

    def arrange(self, view="horizontal"):
        if self.status != "ready":
            raise ValueError(self.status)
        if view not in VIEWS or (view == "spelling" and not self.recognized):
            raise ValueError("Unavailable caption view")

        def cycle(rows):
            return rows[1:] + rows[:1]

        items = cycle(self.items) if view == "rotate" else self.items
        keys = cycle(items) if view == "shift" else items
        rows = tuple(
            volume.Slot(
                "drawing",
                "?",
                item.original.anonymous(),
                ({"box": item.original.box, "turns": self.turns},),
            )
            for item in items
        )
        table = volume.Table("字形", rows)
        return Board(table, tuple(k.key(view) for k in keys), view)

    def evidence(self):
        def point(g):
            return dict(box=g.box, digest=g.digest)

        return dict(
            status=self.status,
            turns=self.turns,
            upright=ink.visual_hash(self.plane),
            size=list(self.plane.size),
            items=[
                dict(
                    original=point(it.original),
                    strip=point(it.strip) if it.strip else None,
                    letters=[point(g) for g in it.letters.cells],
                    reading=it.reading,
                )
                for it in self.items
            ],
        )


class Camera:
    """The default camera cuts labels into pictures and never spells them."""

    def __init__(self, reader, words=None):
        self.reader = reader
        self.words = words

    @classmethod
    def load(cls, *, root=ROOT, recognize=False):
        raw = (root / MOUNT).read_bytes()
        if sha256(raw).hexdigest() != EXPECTED:
            raise ValueError("Change in book camera")
        card = json.loads(raw)

        def asset(k):
            item = card["assets"][k]
            return root / item["file"], item["sha256"]

        detector = BookReader(
            PageGate.load(*asset("route")), PageReader.load(*asset("sensor"))
        )
        words = (
            CaptionReader.load(asset("caption")[0], card["caption"])
            if recognize
            else None
        )
        return cls(detector, words)

    @property
    def parameters(self):
        n = int(self.reader.gate.w.size)
        networks = [self.reader.detector.net]
        if self.words is not None:
            networks.append(self.words.net)
        return n + sum(p.numel() for net in networks for p in net.parameters())

    @torch.inference_mode()
    def read(self, source: bytes):
        page = self.reader.read(ink.photo(source))

        def leaf(status, rows=()):
            return Leaf(
                page.plane,
                int(page.vote.turns) if page.vote.accepted else 0,
                rows,
                status,
                self.words is not None,
            )

        if not page.active:
            return leaf("no_plate")
        indices = tuple(cluster(page.items))
        if not indices:
            return leaf("no_column")
        if len(indices) > volume.MAX_COUNT:
            return leaf("too_many")
        originals = [page.cells.cells[i] for i in indices]
        if len({g.digest for g in originals}) != len(indices):
            return leaf("same_pixels")
        cuts = vertical(page.plane, page.items, indices)
        readings = (
            [r.label for r in self.words.read(page.plane, page.items, indices)]
            if self.words is not None
            else [None] * len(cuts)
        )
        items = tuple(
            Item(g, k.evidence, k.letters, tag)
            for g, k, tag in zip(originals, cuts, readings, strict=True)
        )
        return leaf("ready", items)


@dataclass(frozen=True)
class Board:
    table: volume.Table
    keys: tuple[Image.Image | None, ...]
    view: str

    def render(self, *, labels=True):
        # The model sees a compact photographic copy. The table stores originals.
        count = len(self.table.rows)
        if len(self.keys) != count:
            raise ValueError("Caption count changed")
        w, head, h = 760, 68, 144
        result = Image.new("RGB", (w, head + h * count), "white")
        pen = ImageDraw.Draw(result)
        result.paste(volume.strip(self.table.title), (22, 10))
        boxes = []

        def place(im, x, y, width, height, enlarge):
            scale = min(width / im.width, height / im.height, enlarge)
            if scale != 1:
                im = im.resize(
                    (max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                    Image.Resampling.LANCZOS,
                )
            top = y + (height - im.height) // 2
            result.paste(im, (x, top))
            return (x, top, x + im.width, top + im.height)

        for i, (row, key) in enumerate(zip(self.table.rows, self.keys, strict=True)):
            y = head + i * h
            pen.line((0, y, w - 1, y), fill="black" if not i else "#cccccc", width=2)
            place(volume.strip(str(i + 1)), 18, y, 68, h, 1)
            if labels and key is not None:
                place(key, 116, y + 6, 350, h - 12, 2.0)
            boxes.append(
                place(row.ink.original().convert("RGB"), 492, y + 6, 244, h - 12, 1.0)
            )
        return result, tuple(boxes)


def write(
    model,
    update,
    writer,
    board,
    questions,
    *,
    mixed=False,
    before_feedback=None,
    intervene=None,
):
    """One page, one or more independent questions. Text is printed at the input."""
    if mixed and writer is None:
        raise ValueError("Missing mixed writer")
    with model.lock, torch.inference_mode():
        page = library.photograph(model.proc, board)
        views = [
            session.show(model.proc, model.detector, q, prompt.ASK) for q in questions
        ]
        jobs = [(v.plane, page, board.table) for v in views]
        kw = dict(before_feedback=before_feedback, intervene=intervene)
        if mixed:
            results = inline.generate(model.trunk, model.proc, writer, jobs, **kw)
        else:
            results = library.select(model.trunk, model.proc, jobs, update, **kw)
        return list(zip(views, results, strict=True))


def adapters(model, page_pin, inline_pin=None):
    """Restore the same two terminal updates without opening a shelf or a title model."""
    from safetensors.torch import load_file

    spec = json.loads(reference.RECEIPT.read_bytes())
    if (
        not page_pin
        or page_pin != spec["weights"]
        or runtime.sha(reference.WEIGHTS) != page_pin
        or spec["gpu"]["base"]["sha256"] != model.about["base"]
        or spec["gpu"]["revision"] != model.about["revision"]
        or spec["order"]["steps"] != 1024
        or spec["parameters"] != 6225920
        or spec["initial"] == spec["terminal"]
        or spec["weight_bytes"] != reference.WEIGHTS.stat().st_size
    ):
        raise ValueError("Unexpected page update")
    update = network.Update(model.trunk)
    state = load_file(reference.WEIGHTS)
    if any(
        t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state.values()
    ):
        raise ValueError("Invalid page update")
    update.load_state_dict(state, strict=True)
    update.eval().requires_grad_(False).to(model.trunk.device)
    writer = None
    if inline_pin is not None:
        writer, _ = inline_reading.restore(
            model, "split", reference.RECEIPT, inline_pin
        )
    return update, writer


def materials(leaf, board):
    files = {"scan.png": png(leaf.plane)}
    detail = leaf.evidence()
    if board is not None:
        image, boxes = board.render()
        files["numbered.png"] = png(image)
        cells = Folio(tuple(r.ink for r in board.table.rows))
        files["alphabet.eqg"] = Carrier.make(lexicon(), cells).payload
        detail.update(view=board.view, previews=boxes, rows=board.table.records())
        for j, (row, key) in enumerate(
            zip(board.table.rows, board.keys, strict=True), 1
        ):
            files[f"originals/{j}.png"] = png(row.ink.original())
            if key is not None:
                files[f"labels/{j}.png"] = png(key)
    return detail, files


def reply_files(board, request, result):
    files = {
        "answer.eqg": result.packet.payload,
        "answer.png": exchange.preview(result.packet.ink),
    }
    info = dict(
        question=exchange.view(files, "question", request), answer=result.record()
    )
    if isinstance(result, inline.Mixed):
        files["marks.eqg"] = Carrier.make(lexicon(), result.raw.strip_labels()).payload
        info["runs"] = []
        for j, (part, image) in enumerate(inline_reading.runs(result, board.table), 1):
            f = f"written/{j}.png"
            files[f] = image
            info["runs"].append(dict(**part, file=f))
        actual = [p["address"] for p in info["runs"] if p["address"] is not None]
    else:
        actual = [j for j in result.actions if j]
    info["quoted"] = []
    for j, index in enumerate(actual, 1):
        item = board.table.rows[index - 1]
        name = f"quoted/{j}.png"
        files[name] = png(item.ink.original())
        info["quoted"].append(
            dict(
                position=index,
                file=name,
                box=item.addresses[0]["box"],
                digest=item.ink.digest,
            )
        )
    return info, files


def main():
    import cv2

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scan", type=Path)
    q = ap.add_mutually_exclusive_group()
    for k in ("question", "image", "glyphs", "tokens"):
        q.add_argument("--" + k)
    ap.add_argument(
        "--mixed",
        action="store_true",
        help="Write a free mixture of typed words and original crops",
    )
    ap.add_argument("--device", choices=("cpu", "0", "1"), default="cpu")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Choose an unused directory")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    photo = exchange.read("image", args.scan)
    camera = Camera.load()
    leaf = camera.read(photo)
    board = leaf.arrange() if leaf.status == "ready" else None
    meta, files = materials(leaf, board)
    meta.update(
        file=sha256(photo).hexdigest(),
        camera=EXPECTED,
        camera_parameters=camera.parameters,
    )
    for key in ("question", "image", "glyphs", "tokens"):
        value = getattr(args, key)
        if value is None or board is None:
            continue
        question = exchange.read("text" if key == "question" else key, value)
        # Always Split for the scan comparison, independently of the shelf recommendation.
        page = json.loads(reference.RECEIPT.read_bytes())["weights"]
        extra = None
        if args.mixed:
            extra = json.loads(
                (
                    reference.RECEIPT.parent.parent / "inline-glyphs/split.json"
                ).read_bytes()
            )["weights"]
        with runtime.machine(args.device) as d:
            model = runtime.load("untouched", device=d)
            update, writer = adapters(model, page, extra)
            [(request, result)] = write(
                model, update, writer, board, [question], mixed=args.mixed
            )
            out, more = reply_files(board, request, result)
            meta.update(**out, model=model.about, page_update=page, split_update=extra)
            files.update(more)
    meta["files"] = {k: sha256(b).hexdigest() for k, b in files.items()}
    exchange.save(args.out, meta, files)
    print(
        json.dumps(
            dict(
                status=leaf.status,
                drawings=len(leaf.items),
                reply=meta.get("quoted"),
                stop=meta.get("answer", {}).get("stop"),
                output=str(args.out),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
