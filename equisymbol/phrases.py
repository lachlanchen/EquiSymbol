"""Read or write from a picture, a visual stream or a typed page.

An uncut photograph goes through the trained line camera. Open it once and
ask several questions. An edit changes the sign used for reasoning, while
the source and coordinates always retain the original pixels.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json

import torch
import numpy as np
from PIL import Image
from radial.stream_folio import Folio

from . import field, open_page as cached, page_flow, reading_session as session
from .field_system import Open, _quotation
from .phrase_system import System, Observed, LIMIT
from .uncertain_page import Field
from .visual_features import MIN_POSTERIOR


@dataclass(frozen=True)
class View:
    field: session.Layer
    optical: object | None = None

    def __len__(self):
        return len(self.field)

    def replace(self, index, glyph):
        return replace(self, field=self.field.replace(index, glyph))


class Page(Open):
    @torch.inference_mode()
    def observe(self, question):
        r = self.model
        surface = self.native.field
        if self.camera == "marks":
            return replace(r.separated(question, self.slice(0, len(self))), field=surface)
        q = r.model.prepare(question).working.visual
        if not len(q) or len(q) + len(self) > LIMIT or self.native.optical is None:
            raise ValueError("Use a complete question and passage fitting 960 marks")
        state = self.native.optical
        labels, query, keep, head = r._question(q)
        if r.device.type == "cuda":
            with torch.cuda.device(r.device):
                overlaps = cached._look_cuda(state, r.keys, r.scale, query, keep)
        else:
            single, yes, indexes = session._classes(query, keep)
            overlaps = cached._look(state, r.keys, r.scale, single, yes).index_select(0, indexes)
        p = overlaps.cpu().numpy()
        optics = state.mean
        keys = np.concatenate(
            (np.fromiter(map(r._key, q.cells), dtype=np.uint16), r.rank[surface.base.choices])
        )
        if surface.changes:
            optics, layout = session._intervene(p, optics, q, surface.changes, r)
            for i, g in surface.changes:
                keys[len(q) + i] = r._key(g)
        else:
            layout = page_flow.run_probabilities(labels, p)
        return Observed(surface, q, head, optics, layout, keys)

    @torch.inference_mode()
    def ask(self, question):
        return _quotation(self.observe(question).answer(self.model.attention))


@torch.inference_mode()
def open_page(r, source):
    photo = isinstance(source, Image.Image) or (
        isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
    )
    raw = session._frame_or_image(source) if photo else source
    if not photo or isinstance(raw, Folio):
        scene = r.language.prepare(raw)
        base = session._Fixed(scene.original.visual.strip_labels(), scene.working.visual.strip_labels())
        return Page(r, "marks", None, View(session.Layer(base)))
    im, plane, _ = page_flow.unpack(raw)
    boxes, spaces, states = r._located(plane) if plane is not None else r._centers(im)
    gap = torch.as_tensor(spaces, dtype=torch.bool, device=r.device)
    state = None
    if len(states) >= LIMIT:
        dummy = torch.zeros(1, dtype=torch.long, device=r.device)
        summary = r._moments(states, gap, dummy, dummy.bool(), False)[0][:3]
    else:
        args = (
            r.eye.key(states).to(r.keys.dtype).contiguous(),
            r.keys,
            r.values,
            r.scale,
            r.space.slots,
            gap,
            MIN_POSTERIOR,
        )
        if r.device.type == "cuda":
            with torch.cuda.device(r.device):
                summary, state = cached._measure_cuda(*args)
        else:
            summary, state = cached._measure(*args)
        # The phrase model uses a point image feature at each site, with
        # full posterior probabilities for the question correspondence.
        state = replace(state, mean=r.embeddings.index_select(0, summary[0].long()))
        summary = summary.cpu().numpy()
    if not np.isfinite(summary).all():
        raise ValueError("Invalid camera observations")
    choice = summary[1].astype("i4")
    conf = summary[2].copy()
    conf[spaces] = 1
    for x in (boxes, choice, conf):
        x.setflags(write=False)
    args = (im, boxes, choice, conf, r.register)
    base = Field(*args) if plane is None else page_flow.GrayField(*args, plane)
    return Page(r, "lines", None, View(session.Layer(base), state))


def main(argv=None):
    parser = field.parser()
    parser.description = __doc__
    for action in parser._actions:
        if action.dest == "action":
            action.choices = ("open", "read", "write")
        if action.dest == "sites":
            import argparse

            action.help = argparse.SUPPRESS
    args = parser.parse_args(argv)
    field.validate(args)
    torch.set_num_threads(1)
    model = System.load(args.manifest, args.sha256, device=args.device)
    out = field.execute(args, model)
    print(
        json.dumps(
            dict(
                result=str(args.output / "result.json"),
                length=out["length"],
                camera=out["camera"],
                answers=[x.get("spelling", {}).get("text") for x in out["answers"]],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
