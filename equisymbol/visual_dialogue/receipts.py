"""A receipt is a page of marks. Return a form, its ink and its locations."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.visible_reply import Carrier
from . import amount_lens as m, ink, occupancy

DEFAULT = (
    Path(__file__).resolve().parents[2] / "models" / "glyph-stream" / "amount-reader"
)
CONDITIONS = ("independent", "constrained", "joint")


class Machine(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector = m.Retina()
        self.pen = m.Pen()
        self.allocate = m.Allocation()

    def forward(self, raw):
        high = raw.float() * (1 / 255)
        centres, attr = m.pick(self.detector(F.avg_pool2d(high, 2, 2)))
        bands = m.sample(high, m.window(centres, band=True))
        strips = m.sample(high, m.window(centres))
        paths = self.pen(strips).argmax(-1)
        logits, _ = self.allocate(bands, centres, attr)
        # One synchronous return. Every event ID is exactly representable.
        records = torch.cat((m.boxes(centres)[0], paths.float()), dim=-1)
        return torch.cat((logits.flatten(), records.flatten()), dim=0)


def weights(condition):
    if condition not in CONDITIONS:
        raise ValueError("Choose independent, constrained or joint assignment")
    return ("detector", "pen", "joint" if condition == "joint" else "independent")


def grey(page):
    frame = cv2.resize(
        np.asarray(page.convert("L")), m.HIGH[::-1], interpolation=cv2.INTER_LINEAR
    )
    return torch.from_numpy(frame[None, None])


def locate(size, boxes):
    """Return enclosing integral source boxes including a possible degenerate site."""
    W, H = size
    if (
        min(W, H) < 1
        or not np.isfinite(boxes).all()
        or (boxes < 0).any()
        or (boxes > 1).any()
    ):
        raise ValueError("Invalid image or site coordinates")
    return [
        [math.floor(x * W), math.floor(y * H), math.ceil(u * W), math.ceil(v * H)]
        for x, y, u, v in boxes.tolist()
    ]


def unpack(returned):
    offset = (1 + m.SITES) * m.D
    scores = returned[:offset].reshape(1, m.D, m.SITES + 1)
    extra = returned[offset:].reshape(m.SITES, -1)
    if not np.isfinite(returned).all() or extra.shape[1] != 44:
        raise ValueError("Invalid allocation or pen path")
    events = extra[:, 4:]
    ids = events.astype(np.int64)
    if not np.array_equal(ids, events) or ids.min() < 0 or ids.max() > len(m.ALPHABET):
        raise ValueError("Unexpected event")
    return scores, extra[:, :4], ids.tolist()


def collapse(events):
    if not events:
        raise ValueError("Missing event path")
    prev = 0
    out = []
    for idx in events:
        if idx and idx != prev:
            out.append(idx)
        prev = idx
    return out


@dataclass
class Form:
    """The visible result. Coordinates, scores and 24 raw paths stay available."""

    fields: list
    boxes: list
    paths: list
    scores: list
    packets: dict[str, bytes]

    def as_dict(self):
        return dict(
            fields=self.fields,
            boxes=self.boxes,
            paths=self.paths,
            scores=self.scores,
            packets={k: sha256(x).hexdigest() for k, x in self.packets.items()},
        )


class Printer:
    """Realise the pen's decisions as anonymous cells before reading characters."""

    def __init__(self):
        self.table = lexicon()
        self.cells = (
            self.table.alphabet.spelling.render(("?" + m.ALPHABET).encode())
            .strip_labels()
            .cells
        )

    def form(self, page, returned, joint):
        scores, intervals, paths = unpack(returned)
        selected = occupancy.solve(scores, joint=joint)[0].tolist()
        boxes = locate(page.size, intervals)
        files = {}
        fields = []
        for label, ix in zip(m.NAMES, selected, strict=True):
            # 0 in selected is vacancy. A pen blank does not enter the stream.
            symbols = collapse(paths[ix - 1]) if ix else [0]
            marks = Folio(tuple(self.cells[u] for u in symbols))
            witness = answer = value = None
            if len(marks):
                packet = Carrier.make(self.table, marks)
                value = "".join(packet.characters)
                if packet.corrections:
                    raise ValueError("Corrupt output packet")
                answer = label + ".eqg"
                files[answer] = packet.payload
            if ix:
                x, y, r, b = boxes[ix - 1]
                if x < r and y < b:
                    fragment = Glyph.from_image(page.crop((x, y, r, b)))
                    evidence = Carrier.make(self.table, Folio((fragment,)))
                    witness = label + "-source.eqg"
                    files[witness] = evidence.payload
            status = (
                "absent"
                if not ix
                else "complete"
                if witness and answer
                else "incomplete"
            )
            fields.append(
                dict(
                    name=label,
                    site=ix,
                    answer=answer,
                    witness=witness,
                    value=value,
                    status=status,
                )
            )
        return Form(fields, boxes, paths, scores[0].tolist(), files)


class Compiled:
    """Capture the steady-state tensor path. The returned host array owns its bytes."""

    def __init__(self, net, device):
        self.net = net
        self.device = device
        self.graph = None
        self.example = torch.empty((1, 1, *m.HIGH), dtype=torch.uint8, device=device)

    @torch.no_grad()
    def capture(self, example):
        if self.device.type != "cuda":
            raise RuntimeError("CUDA is required for graph replay")
        if self.graph is not None:
            raise RuntimeError("Already captured")
        self.example.copy_(example)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                eager = self.net(self.example)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = self.net(self.example)
        graph.replay()
        if not torch.equal(out, eager):
            raise ValueError("Graph differs from the ordinary training-page pass")
        self.graph = graph
        self.out = out

    @torch.no_grad()
    def evaluate(self, raw):
        self.example.copy_(raw)
        if self.graph is None:
            result = self.net(self.example)
        else:
            self.graph.replay()
            result = self.out
        return result.cpu().numpy()


class Reader:
    """Single-image reader. A reused instance serialises access to its input buffer."""

    def __init__(self, compiled, printer, condition, parameters, pins):
        self.compiled = compiled
        self.printer = printer
        self.condition = condition
        self.lock = Lock()
        self.parameters = parameters
        self.pins = pins

    @classmethod
    def load(cls, folder=DEFAULT, *, device="cpu", condition="joint", expected=None):
        parts = weights(condition)
        model = Machine()
        pins = {}
        for name, layer in zip(
            parts, (model.detector, model.pen, model.allocate), strict=True
        ):
            path = Path(folder) / (name + ".safetensors")
            pins[name] = sha256(path.read_bytes()).hexdigest()
            if expected is not None and expected[name] != pins[name]:
                raise ValueError("Wrong weights for " + name)
            layer.load_state_dict(load_file(path), strict=True)
        if not torch.equal(model.pen.code, m.simplex(len(m.ALPHABET) + 1)):
            raise ValueError("Incompatible alphabet")
        dev = torch.device(device)
        model.eval().to(dev, memory_format=torch.channels_last)
        model.requires_grad_(False)
        return cls(
            Compiled(model, dev),
            Printer(),
            condition,
            sum(p.numel() for p in model.parameters()),
            pins,
        )

    def capture(self, training_photo):
        with self.lock:
            self.compiled.capture(grey(training_photo))

    def page(self, image):
        with self.lock:
            out = self.compiled.evaluate(grey(image))
            return self.printer.form(image, out, self.condition != "independent")

    def read(self, data):
        return self.page(ink.photo(data))
