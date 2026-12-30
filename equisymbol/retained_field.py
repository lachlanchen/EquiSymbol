"""Keep a photographed page open at the output of the learned centre detector.

One owner can open several pages and revisit them in any order. The saved
tensors do not reference a graph replay buffer. Language features and matches
are reconstructed at each question, independent of the earlier prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json

import numpy as np
import torch

from . import field, page_flow
from .field_system import OneField, Open, _SharedSession
from .reading_session import Layer, _intervene
from .uncertain_page import Field, Observation, Reply
from .visual_runs import MAX_CELLS, expected


@dataclass(frozen=True)
class Selection:
    answer: Reply


@dataclass(frozen=True)
class Detected:
    """One vector per measured location, with separate evidence and edits."""

    field: Layer
    reader: page_flow.FlowReader
    _states: torch.Tensor | None
    _spaces: torch.Tensor | None

    def __len__(self):
        return len(self.field)

    def replace(self, position, mark):
        return replace(self, field=self.field.replace(position, mark))

    def glyphs(self, *, original=False):
        return self.field.stream(proposed=not original)

    @property
    def activation_bytes(self):
        return sum(
            t.element_size() * t.numel()
            for t in (self._states, self._spaces)
            if t is not None
        )

    @torch.inference_mode()
    def ask(self, question):
        reader = self.reader
        q = reader.model.prepare(question).working.visual
        if not len(q) or len(self) + len(q) > MAX_CELLS or self._states is None:
            raise ValueError("Complete request exceeds the reading window")
        labels, query, keep, head = reader._question(q)
        summary, _, mean = reader._moments(
            self._states, self._spaces, query, keep, True
        )
        # The printed register must depend only on the photograph. Do not
        # show a different working mark just because the user changed a prompt.
        if not np.array_equal(summary[1], self.field.base.choices):
            raise ArithmeticError("Working glyphs changed during reading")
        probs = summary[3:]
        if self.field.changes:
            mean, soft = _intervene(probs, mean, q, self.field.changes, reader)
        else:
            soft = (page_flow.run_probabilities if reader.sparse else expected)(
                labels, probs
            )
        obs = Observation(self.field, q, head, None, mean, None, soft, reader.empty)
        i, j, p = reader.attention(*obs.positions("runs"), len(q))
        return Selection(
            Reply(
                self.field.stream(i, j),
                self.field.stream(i, j, proposed=True),
                i,
                j,
                p,
                self.field,
            )
        )


@torch.inference_mode()
def _detected(reader, image, plane, detected):
    """Copy all retained tensors before the next graph replay."""
    rects, gaps, x = detected
    spaces = torch.tensor(gaps, dtype=torch.bool, device=reader.device)
    states = x.detach().clone(memory_format=torch.contiguous_format)
    dummy = torch.zeros(1, dtype=torch.long, device=reader.device)
    transport = reader._moments(states, spaces, dummy, dummy.bool(), False)[0]
    choice = transport[1].astype("i4")
    confidence = transport[2].copy()
    confidence[gaps] = 1
    boxes = np.array(rects, copy=True)
    for a in boxes, choice, confidence:
        a.setflags(write=False)
    items = (image, boxes, choice, confidence, reader.register)
    base = Field(*items) if plane is None else page_flow.GrayField(*items, plane)
    if len(boxes) >= MAX_CELLS:
        # The entire stream can still be inspected or written from a window.
        states = spaces = None
    return Detected(Layer(base), reader, states, spaces)


class RetainedField(OneField):
    """OneField with reusable optical states using the same path as read()."""

    @torch.inference_mode()
    def open(self, source):
        view = self.route(source)
        if view.camera == "scan":
            data = self.scans.prepare(view.source)
        elif view.camera == "marks":
            if self.sessions is None:
                self.sessions = _SharedSession(self.lines)
            data = self.sessions.open(view.source)
        else:
            image, plane, _ = page_flow.unpack(view.source)
            locations = (
                self.lines._centers(image)
                if plane is None
                else self.lines._located(plane)
            )
            data = _detected(self.lines, image, plane, locations)
        return Open(self, view.camera, view.logit, data)


def main(argv=None):
    cli = field.parser()
    cli.description = __doc__
    args = cli.parse_args(argv)
    field.validate(args)
    torch.set_num_threads(1)
    net = RetainedField.load(
        args.manifest, args.sha256, device=args.device, capture=args.device == "cuda"
    )
    out = field.execute(args, net)
    brief = dict(
        result=str(args.output / "result.json"),
        length=out["length"],
        camera=out["camera"],
        answers=[v.get("spelling", {}).get("text") for v in out["answers"]],
    )
    print(json.dumps(brief, ensure_ascii=False))


if __name__ == "__main__":
    main()
