"""Answer questions about an unmarked vertical strip of historical drawings."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import load
import torch
from radial.stream_answers import respond
from radial.stream_drawing import Memory, visual_keys, strokes
from radial.stream_illustrator import restore, HERE
from radial.ilm.tokens import lexicon, Pieces
from radial.stream_folio import Folio
from .visible_reply import Carrier
from .scan_alphabet import Camera
from .visual_dialogue import caption_order as model, ink, letterpress

BASE = Path(__file__).resolve().parents[1]
E = BASE / "evidence/stream-v1/paired-ink"
INVENTORY = "1d9224f80f2d0b79f6b640ba366d9ae73102f839f226ba6bc42cc52ace9d6398"


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Unexpected contents of " + path.name)
    return raw


class Print:
    """The printer and the reader share no annotation on the emitted cells."""

    def __init__(self, labels):
        self.letters = {
            s: ink.typeset(s).strip_labels() for s in labels if s is not None
        }
        inventory = json.loads(
            checked(E.parent / "visual-typesetting/inventory.json", INVENTORY)
        )
        for name, digest in inventory["fonts"].items():
            checked(ink.FONT_HOME / name, digest)
        # The precomputed *collisions* span the larger independent alphabet.
        # Render only the small set needed to identify these classes.
        self.alpha = {}
        for key in sorted({s for name in self.letters.keys() for s in name}):
            if key in letterpress.repertoire():
                self.alpha.setdefault(ink.letter(key).digest, []).append(key)
        for a in inventory["aliases"]:
            self.alpha[a["tile"]] = a["characters"]

    def read(self, run):
        cells = letterpress.read(run, self.alpha)
        return "".join(cells) if None not in cells else None


def question(value):
    """Turn written questions into ink. Images use the local optical frontend."""
    if isinstance(value, Carrier):
        line = value.ink
    elif isinstance(value, Folio):
        line = value
    elif isinstance(value, (Pieces, str)):
        line = ink.typeset(value)
    elif isinstance(value, bytes):
        from radial.stream_illustrator import Viewfinder
        from radial.stream_unified import Layer

        line = Layer(Viewfinder.load(HERE), lexicon())(value).folio
    else:
        raise ValueError("Supply a printed question or a glyph stream")
    if not 0 < len(line) <= model.LIMIT:
        raise ValueError("Use 1 to 256 visible glyphs")
    return line.strip_labels()


@dataclass(frozen=True)
class Instruction:
    location: int
    units: tuple
    evidence: dict

    def record(self):
        return dict(location=self.location, units=self.units, **self.evidence)


@torch.inference_mode()
def intent(net, q):
    x = strokes(q)
    scope, order, flip, sites = net(x[None], torch.tensor([len(q)]))
    if not all(t.isfinite().all() for t in (scope, order, flip, sites)):
        raise ValueError("Invalid predicted distribution")
    return Instruction(
        model.LOC[int(scope.argmax())],
        model.UNITS[int(order.argmax())],
        dict(
            scope=scope[0].softmax(-1).tolist(),
            order=order[0].tolist(),
            inversion=float(flip[0].sigmoid()),
            sites=sites[0].tolist(),
        ),
    )


@dataclass(frozen=True)
class Reply:
    status: str
    selected: tuple
    runs: tuple
    packet: Carrier | None

    def record(self):
        return dict(
            status=self.status,
            selected=self.selected,
            runs=self.runs,
            length=len(self.packet.ink) if self.packet else 0,
            stop="complete" if self.packet is not None else self.status,
        )


def address(instruction, leaf, original):
    if leaf.status != "ready":
        return leaf.status, ()
    pos = instruction.location
    if pos == 0:
        if original is None:
            return "unresolved", ()
        return "selected", tuple(original.indices)
    if pos not in model.LOC or abs(pos) > len(leaf.items):
        return "outside_column", ()
    return "selected", (pos - 1 if pos > 0 else len(leaf.items) + pos,)


def write(instruction, leaf, original, printer, *, shift=False):
    """Commit the selected address before reading either of its output planes."""
    if instruction.units not in model.UNITS:
        raise ValueError("Invalid output dimensions")
    status, chosen = address(instruction, leaf, original)
    if status != "selected":
        return Reply(status, (), (), None)
    cells = []
    runs = []
    for j in chosen:
        if (
            isinstance(j, bool)
            or not isinstance(j, int)
            or not 0 <= j < len(leaf.items)
        ):
            raise ValueError("Lost a physical address")
        for kind in instruction.units:
            k = (j + 1) % len(leaf.items) if shift and kind != "drawing" else j
            item = leaf.items[k]
            if kind == "type":
                if item.strip is None or item.reading not in printer.letters:
                    return Reply("unreadable_caption", chosen, (), None)
                chunk = printer.letters[item.reading]
            else:
                glyph = item.original if kind == "drawing" else item.strip
                if glyph is None:
                    return Reply("no_caption", chosen, (), None)
                chunk = Folio((glyph.anonymous(),))
            runs.append(dict(kind=kind, address=k, start=len(cells), cells=len(chunk)))
            cells.extend(chunk.cells)
    packet = Carrier.make(lexicon(), Folio(tuple(cells)))
    for run in runs:
        j, n = run["start"], run["cells"]
        line = Folio(packet.ink.cells[j : j + n])
        run["image"] = line.fingerprint
        if run["kind"] == "type":
            run["text"] = printer.read(line)
    return Reply("selected" if chosen else "empty", chosen, tuple(runs), packet)


@dataclass(frozen=True)
class OpenPage:
    reader: object
    leaf: object
    memory: Memory | None

    def locate(self, q):
        if self.memory is None:
            return None
        return respond(self.memory, self.reader.pointer.signals(q))

    def ask(self, value):
        q = question(value)
        plan = intent(self.reader.net, q)
        chosen = self.locate(q) if not plan.location else None
        return q, plan, write(plan, self.leaf, chosen, self.reader.printer)


class Reader:
    def __init__(self, net, camera, pointer, printer):
        self.net = net
        self.camera = camera
        self.pointer = pointer
        self.printer = printer

    @classmethod
    def load(cls, pin):
        fit = json.loads(checked(E / "fit.json", pin))
        net = model.Question()
        net.load_state_dict(
            load(checked(E / "question.safetensors", fit["weights"])), strict=True
        )
        if sum(p.numel() for p in net.parameters()) != fit["parameters"]:
            raise ValueError("Unexpected network")
        camera = Camera.load(recognize=True)
        lens = SimpleNamespace(print_reader=SimpleNamespace(caption=camera.words))
        pointer = restore(lens, HERE, "search")
        assert pointer.caption_net is camera.words.net
        return cls(
            net.eval().requires_grad_(False),
            camera,
            pointer,
            Print(camera.words.labels),
        )

    @property
    def parameters(self):
        return dict(
            camera=self.camera.parameters,
            address=sum(p.numel() for p in self.pointer.net.parameters()),
            order=sum(p.numel() for p in self.net.parameters()),
        )

    @torch.inference_mode()
    def open(self, page_png):
        leaf = self.camera.read(page_png)
        mem = None
        if leaf.status == "ready":
            source = Folio(tuple(it.original.anonymous() for it in leaf.items))
            keys = visual_keys(
                self.pointer.caption_net,
                leaf.plane,
                [it.original.box for it in leaf.items],
            )
            mem = Memory(source, range(len(source)), keys)
        return OpenPage(self, leaf, mem)
