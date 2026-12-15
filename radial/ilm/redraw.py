"""A feedback pen for an ILM visual tape. Optional, separately measured model."""

from __future__ import annotations

from pathlib import Path
from functools import cached_property
import torch
from safetensors.torch import load_file
from ..stream_selection_base import ROOT, asset
from .. import stream_written_page as native
from ..stream_print_feedback import Renderer, ProjectedPaint
from .writing import addresses
from .language import Reply, Lens
from .tokens import lexicon

WEIGHTS = "3f138e835b35974b4385f27bc71445dbdd387a15bee3530d75c862a552ff7409"
PAPER = "79e1ebe736ddb9dcfe518e9d672325ee0148586adac403cb6fea8e2d66fe153c"
FOLDER = ROOT / ".local/stream-v1/ilm/redraw"


def inverse(tiles, labels):
    unique = {}
    for raw, label in zip(tiles, labels, strict=True):
        key = bytes(raw)
        unique[key] = label if key not in unique else None
    return unique


class FeedbackPen:
    """Print a measured stamp before it can influence the next action.

    raw preserves the unrestricted proposals, distance uses integer pixel
    distances and address uses the frozen three-factor spelling classifier.
    The exact name projection and the learned readback are separate.
    """

    def __init__(self, folder=FOLDER, *, device="cpu", mode="address"):
        if mode not in ("address", "distance", "raw"):
            raise ValueError("Choose address, distance or raw")
        self.mode = mode
        root = Path(folder).resolve(strict=True)
        w = asset(root, "writer.safetensors", WEIGHTS)
        p = asset(root, "projection.safetensors", PAPER)
        photo = load_file(str(p))
        names = photo.pop("codepoints")
        self.ink = photo.pop("palette")
        self.labels = "".join(map(chr, names.tolist()))
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            net = native.pen.Writer()
            head = native.visual.Names()
            eye = native.visual.camera(device=device)
        net.load_state_dict(load_file(str(w)), strict=True)
        head.load_state_dict({k.removeprefix("names."): v for k, v in photo.items()}, strict=True)
        self.readout = native.visual.Interpreter(head.eval().requires_grad_(False).to(device))
        self.writer = native.Writer(eye, net.eval().requires_grad_(False).to(device))
        if mode != "raw":
            renderer = Renderer(
                self.ink.to(device),
                self.labels if mode == "address" else None,
                self.readout.net if mode == "address" else None,
            )
            net.paint = ProjectedPaint(net.paint, renderer)

    @cached_property
    def exact(self):
        return inverse(self.ink.numpy(), self.labels)

    def write(
        self,
        question,
        source=None,
        *,
        maximum=192,
        project=True,
        cache=True,
        prefix=None,
        boundaries=None,
    ):
        if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 2048:
            raise ValueError("Choose 1 to 2048 actions")
        if prefix is None and boundaries is not None:
            raise ValueError("A prefix is required for boundaries")
        prior = () if prefix is None else native.reenter(prefix, boundaries)
        page = native.Page.query(question, passage=source)
        answer = self.writer.write(
            page, prefix=prior, maximum=maximum, width=4096, cache=cache, full=False
        )
        cells = answer.cells.strip_labels()
        targets = addresses(page, len(question))
        labels = []
        places = []

        for step, event in enumerate(answer.decisions.events):
            if event.verb == native.pen.DRAW:
                tile = native.read_bytes(cells.cells[len(places)])
                if event.ink != tile:
                    raise ArithmeticError("Changed stamp")
                labels.append(self.exact.get(tile) if project else None)
                places.append(dict(step=step, action="draw"))
            elif event.verb == native.pen.LIFT:
                for i in range(event.begin, event.end + 1):
                    if page.positions[i] != cells.cells[len(places)]:
                        raise ArithmeticError("Changed original")
                    labels.append(None)
                    places.append(dict(step=step, action="lift", **targets[i]))
            elif event.size:
                raise ArithmeticError("Unexpected writer decision")
        trace = dict(
            weights=WEIGHTS,
            renderer=self.mode,
            prior=len(prior),
            events=answer.trace(),
            boundaries=native.boundary(answer.parts),
            lookup=answer.lookup,
        )
        if project:
            trace["reading"] = native.interpret(answer, self.readout, known=lexicon().known)
        return Reply(cells, Lens(tuple(labels)), answer.stop, tuple(places), trace=trace)
