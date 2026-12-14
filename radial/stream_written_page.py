"""Images into a visual sentence, and a visual sentence back into images.

A sheet consists of structural roles and opaque RGBA cells. Digital names
are not part of an Observation, an Event, the feedback or the image result.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import NamedTuple
import json
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from .stream_folio import Glyph, Folio
from . import stream_page_fill as visual
from . import stream_visible_reply as pen
from . import stream_visible_steps as sampling
from .stream_selection_base import ROOT, asset

DOC = visual.ROOT_DOC / "writing"
LOCAL = Path(".local/stream-v1/page-encoder/writing/writer")
BATCHES = "4619d61d29ed504cf365a56c574afeb9ad91527126a8f8a955f0f192c4dc236d"
POLICY = "0fd8561a0bb1869288add766f3f6a7908fcf3f8df1bedfea8079a042f09c327c"
RELEASE = ""
# Marker indices are offset by one so that a cell of ink needs no marker.
END, START, USER, ASSISTANT, SOURCE, PICTURE, ANSWER, SYSTEM, FIELD, MARK, SPACE, SEGMENT, FIND = range(
    1, 14
)


@dataclass(frozen=True)
class Page:
    positions: tuple[int | Glyph, ...]

    def __post_init__(self):
        if not isinstance(self.positions, tuple) or not 0 < len(self.positions) <= 4096:
            raise ValueError("Use 1 to 4096 complete positions")
        for item in self.positions:
            if isinstance(item, Glyph):
                if item != item.anonymous():
                    raise ValueError("Only unlabeled pixels and roles on this side")
            elif isinstance(item, bool) or not isinstance(item, int) or item not in range(1, 14):
                raise ValueError("Unexpected role")

    @classmethod
    def query(cls, user, *, passage=None, previous=()):
        if not isinstance(user, Folio) or not len(user):
            raise ValueError("Supply a visual question")
        turns = [(USER, user)]
        if passage is not None:
            if not isinstance(passage, Folio) or not len(passage):
                raise ValueError("Supply evidence images")
            turns.append((SOURCE, passage))
        return cls.dialogue((*previous, *turns))

    @classmethod
    def dialogue(cls, turns):
        row = [START]
        for who, images in turns:
            if who not in (USER, SOURCE, ASSISTANT, SYSTEM, PICTURE) or not isinstance(images, Folio):
                raise ValueError("Expected a visual turn")
            row.extend([who, *images.strip_labels().cells, END])
        if len(row) == 1:
            raise ValueError("Empty conversation")
        return cls(tuple([*row, ASSISTANT]))

    def add(self, events, reference):
        if not isinstance(reference, Folio) or not len(reference):
            raise ValueError("Use a nonempty reference")
        if events.stop != "eos" or not events.lookup:
            raise ValueError("A complete request must precede new evidence")
        return Page(
            (
                *self.positions,
                *events.positions(),
                END,
                SOURCE,
                *reference.strip_labels().cells,
                END,
                ASSISTANT,
            )
        )

    @property
    def cells(self):
        return Folio(tuple(x for x in self.positions if isinstance(x, Glyph)))

    @property
    def roles(self):
        return tuple(pen.CELL if isinstance(x, Glyph) else x for x in self.positions)


class View(NamedTuple):
    pixels: torch.Tensor
    roles: torch.Tensor


@torch.inference_mode()
def observe(eye, pages, device, *, align=4):
    """Measure only ink. Align padding with the four-cell encoder groups."""
    if not pages or align < 4 or align % 4:
        raise ValueError("Missing pages or invalid batch alignment")
    b = len(pages)
    n = max(len(q.positions) for q in pages)
    n = ((n + align - 1) // align) * align
    if n > 4096 or b * n > 131072:
        raise ValueError("Use smaller source batches")
    roles = torch.full((b, n), pen.SOURCE_PAD, dtype=torch.long)
    px = torch.zeros((b, n, pen.EYE))
    for i, page in enumerate(pages):
        v = visual.optical(eye, page.cells, set())
        v[:, 128:] = (v[:, 128:] * 255).round() / 255
        r = page.roles
        roles[i, : len(r)] = torch.tensor(r)
        px[i, roles[i] == 0] = v
    return View(px.to(device), roles.to(device))


def square(raw):
    return Glyph.from_image(
        Image.frombytes("L", (16, 16), bytes(raw)).point([255 - i for i in range(256)])
    )


def read_bytes(glyph):
    if glyph.height != 16 or glyph.width != 16:
        raise ValueError("Use an exact 16 by 16 response stamp")
    x = glyph.pixels()
    if (x[:, :, 3] != 255).any() or (x[:, :, :3] != x[:, :, 0:1]).any():
        raise ValueError("Use full-opacity grayscale")
    return (255 - x[:, :, 0]).tobytes()


@dataclass(frozen=True)
class Fragment:
    """A strip to feed back with its visible event boundary.

    For original source rectangles, recover the source view even when the
    original happens to be 16 by 16. For native output stamps, send the
    exact edited byte plane without optical renormalization.
    """

    cells: Folio
    stamps: bool = False

    def __post_init__(self):
        if not isinstance(self.cells, Folio) or not 1 <= len(self.cells) <= 4096:
            raise ValueError("Empty or wide strip")
        if self.stamps:
            for g in self.cells.cells:
                read_bytes(g)

    def tensor(self, eye):
        if self.stamps:
            y = np.frombuffer(b"".join(map(read_bytes, self.cells.cells)), dtype=np.uint8)
            return torch.from_numpy(y.copy()).reshape(-1, pen.AREA)
        m = visual.optical(eye, self.cells.strip_labels(), set())
        return (m[:, 128:] * 255).round().byte()


def feedback(eye, sequence, device):
    if not sequence:
        return None
    if len(sequence) >= 2048:
        raise ValueError("Too many prior events")
    rows = []
    total = 0
    for turn in sequence:
        if isinstance(turn, Fragment):
            total += len(turn.cells)
            if total > 4096:
                raise ValueError("Shorten the prefix")
            raw = turn.tensor(eye)
            n = len(raw)
            piece = (
                torch.stack((raw[0].float(), raw.sum(0, dtype=torch.float32) / n, raw[-1].float())) / 255
            )
            rows.append((piece, pen.INK, n))
        elif turn in (FIND, FIELD):
            rows.append((torch.zeros((3, pen.AREA)), pen.LOOKUP if turn == FIND else pen.FIELD, 0))
        else:
            raise ValueError("Unknown visible event")
    pieces, events, widths = zip(*rows)
    return pen.Canvas(
        torch.stack(pieces)[None].to(device),
        torch.tensor([events], device=device),
        torch.tensor([widths], device=device),
    )


@dataclass(frozen=True)
class Answer:
    decisions: sampling.Emission
    parts: tuple[Fragment | int, ...]

    @classmethod
    def render(cls, page, emission):
        parts = []
        for event in emission.events:
            if event.verb == pen.HALT:
                continue
            if event.verb == pen.DRAW:
                parts.append(Fragment(Folio((square(event.ink),)), True))
            elif event.verb == pen.LIFT:
                cells = page.positions[event.begin : event.end + 1]
                if len(cells) != event.size or any(not isinstance(x, Glyph) for x in cells):
                    raise ValueError("A lift must stay in one uninterrupted field")
                parts.append(Fragment(Folio(cells)))
            else:
                parts.append(FIND if event.verb == pen.FIND else FIELD)
        result = cls(emission, tuple(parts))
        if len(result.cells) != emission.size:
            raise ArithmeticError("Missing physical cells")
        return result

    @property
    def cells(self):
        return Folio(
            tuple(
                item for strip in self.parts if isinstance(strip, Fragment) for item in strip.cells.cells
            )
        )

    @property
    def stop(self):
        return self.decisions.stop

    @property
    def lookup(self):
        return (
            len(self.parts) >= 4
            and self.parts[0] == FIND
            and self.parts.count(FIND) == 1
            and self.parts.count(FIELD) == 1
            and self.parts.index(FIELD) not in (1, len(self.parts) - 1)
        )

    def positions(self):
        return tuple(x for f in self.parts for x in ((f,) if isinstance(f, int) else f.cells.cells))

    def trace(self):
        result = []
        offset = 0
        for event in self.decisions.events:
            data = {k: v for k, v in asdict(event).items() if k != "ink" and v is not None}
            data.update(offset=offset, width=event.size)
            result.append(data)
            offset += event.size
        return result


@dataclass(frozen=True)
class Reading:
    names: tuple[str | None, ...]
    probabilities: tuple[float | None, ...]
    routes: tuple[str, ...]

    def project(self, *, minimum=0.80, opaque="\ufffc"):
        if not 0 <= minimum <= 1:
            raise ValueError("Invalid threshold")
        return "".join(
            c if c is not None and (p is None or p >= minimum) else opaque
            for c, p in zip(self.names, self.probabilities, strict=True)
        )


def interpret(answer, reader, *, known=None):
    """Optional. Classify committed drawings and inspect lifted originals.

    A lifted picture has no suggested name unless the caller supplies a
    decoder and the image exactly replays one of its typed alphabet cells.
    """
    photos = [read_bytes(p.cells.cells[0]) for p in answer.parts if isinstance(p, Fragment) and p.stamps]
    readings = []
    if photos:
        from .stream_picture_check import pack

        raw = torch.from_numpy(np.frombuffer(b"".join(photos), dtype=np.uint8).copy()).view(1, -1, 256)
        result = reader.read(pack(raw))
        readings = list(zip(result.text, result.logp, strict=True))
    alphabet = []
    scores = []
    route = []
    k = 0
    for p in answer.parts:
        if isinstance(p, int):
            continue
        if p.stamps:
            if len(p.cells) != 1:
                raise ValueError("Use one generated stamp per action")
            name, lp = readings[k]
            alphabet.append(name)
            route.append("interpreted")
            scores.append(float(np.exp(lp)))
            k += 1
        else:
            for cell in p.cells.cells:
                name = known(cell) if known else None
                alphabet.append(name)
                route.append("typed" if name is not None else "original")
                scores.append(None)
    if len(alphabet) != len(answer.cells) or k != len(readings):
        raise ValueError("Spelling alignment lost")
    return Reading(tuple(alphabet), tuple(scores), tuple(route))


def release(pin, *, root=ROOT, file=None):
    root = Path(root).resolve()
    spec = json.loads(asset(root, DOC / "fit.json", pin).read_bytes())
    schedule = json.loads(asset(root, DOC / "schedule.json", spec["schedule"]).read_bytes())
    step = spec["steps"]
    target = spec["selected"]
    cfg = pen.Configuration()
    if (
        not 0 < step
        or spec["settings"] != asdict(cfg)
        or schedule["design"] != POLICY
        or schedule["batches"] != spec["batches"]
        or spec["batches"] != BATCHES
        or schedule["replay"] != spec["replay"]
        or spec["encoder"] != schedule["encoder"]
        or target["step"] != step
        or step != schedule["selection"]["updates"]
        or schedule["retained"][-1] != step
        or target["file"] != f"writer-{step:06}.safetensors"
        or spec["parameters"] != schedule["parameters"]
    ):
        raise ValueError("Expected the complete verified visual writer")
    return asset(root, LOCAL / target["file"] if file is None else file, target["weights"]), spec


class Writer:
    def __init__(self, eye, model, spec=None):
        if model.training or eye.training:
            raise ValueError("Use evaluation weights")
        self.camera, self.model, self.spec = eye, model, spec
        self.device = next(model.parameters()).device

    @classmethod
    def load(cls, pin=RELEASE, *, root=ROOT, file=None, device="cpu"):
        file, spec = release(pin, root=root, file=file)
        writer = pen.Writer()
        writer.load_state_dict(load_file(str(file), device="cpu"), strict=True)
        if writer.sizes() != spec["parameters"]:
            raise ValueError("Parameter inventory")
        return cls(
            visual.camera(root=root, device=device), writer.to(device).eval().requires_grad_(False), spec
        )

    @torch.inference_mode()
    def write(self, page, *, prefix=(), **options):
        seen = observe(self.camera, [page], self.device)
        condition = feedback(self.camera, prefix, self.device)
        (run,) = sampling.predict(self.model, *seen, prefix=condition, **options)
        return Answer.render(page, run)

    @torch.inference_mode()
    def write_batch(self, pages, **options):
        view = observe(self.camera, pages, self.device)
        outputs = sampling.predict(self.model, *view, **options)
        return [Answer.render(p, r) for p, r in zip(pages, outputs, strict=True)]


def boundary(parts):
    """Serializable event boundaries only, for a picture-only editable prefix."""
    return dict(
        format="ink-events/1",
        events=[
            ("stamp" if p.stamps else len(p.cells))
            if isinstance(p, Fragment)
            else ("lookup" if p == FIND else "field")
            for p in parts
        ],
    )


def reenter(page, record=None):
    """Recover summary inputs directly from a possibly edited visual strip."""
    if not isinstance(page, Folio) or len(page) > 4096:
        raise ValueError("Use a small visible prefix")
    if record is None:
        # Without boundaries, each original picture constitutes one event.
        return tuple(Fragment(Folio((x,))) for x in page.strip_labels().cells)
    if (
        not isinstance(record, dict)
        or set(record) != {"format", "events"}
        or record["format"] != "ink-events/1"
        or not isinstance(record["events"], list)
        or len(record["events"]) > 2047
    ):
        raise ValueError("Use an ink-events/1 boundary record")
    row = page.strip_labels().cells
    out = []
    pos = 0
    for entry in record["events"]:
        if entry in ("lookup", "field"):
            out.append(FIND if entry == "lookup" else FIELD)
        else:
            stamp = entry == "stamp"
            n = 1 if stamp else entry
            if isinstance(n, bool) or not isinstance(n, int) or not 0 < n <= 4096 or n + pos > len(row):
                raise ValueError("Too few cells or invalid width")
            out.append(Fragment(Folio(row[pos : pos + n]), stamps=stamp))
            pos += n
    if pos != len(row):
        raise ValueError("Unconsumed cells in the edited answer")
    return tuple(out)
