"""Print original page cells inside an unrestricted explanation, one stroke at a time.

The left bracket in emitted ink changes the font for the next decision.
Numbered glyphs then belong to that page. There is no generated-text parser.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from contextlib import nullcontext

import numpy as np
import torch

from . import inline, network, prompt, library, surface, columns, ink_writer

INSTRUCTION = (
    "Use the first image, a numbered reference page, to answer the question in the second image. "
    "Answer in the language of the question. Explain briefly using only the page. "
    "Put each requested example beside its explanation using its row number in square brackets, "
    "one digit per pair of brackets. The reader sees the original drawing or field there. "
    "Give each requested example once, in the requested order. "
    "If something is absent, say so. Do not invent a row."
)
LIMIT = 512


@lru_cache(maxsize=1)
def alphabet():
    ids = inline.ports()
    words = surface.partner().joint.alphabet.words
    digits = [i for i, w in enumerate(words) if any(48 <= b <= 57 for b in w)]
    if len(digits) != 10 or {words[i] for i in digits} != {
        bytes([i]) for i in range(48, 58)
    }:
        raise ValueError("Digits must be single, unambiguous actions")
    return ids


def project(raw, ids, n, active):
    if not 1 <= n <= 9:
        raise ValueError("Invalid number of picture sites")
    z = np.array(raw[: surface.STOPS[-1] + 1], dtype=np.float32, copy=True)
    if z.shape != (surface.STOPS[-1] + 1,):
        raise ValueError("Incomplete readout")
    z[surface.CONTENT + 1 : surface.STOPS[-1]] = -np.inf
    z[list(ids.unused)] = -np.inf
    if active:
        d = list(ids.digits[:n])
        z[list(ids.pictures[:n])] = z[d]
        z[d] = -np.inf
    return z


@dataclass(frozen=True)
class Reply:
    mixed: inline.Mixed
    inputs: tuple[int, ...]
    # Each element is (decision offset, one-based page address).
    citations: tuple[tuple[int, int], ...]
    mode: str

    def record(self):
        return dict(
            record=self.mixed.record(),
            inputs=list(self.inputs),
            citations=[list(v) for v in self.citations],
            mode=self.mode,
        )

    def text(self, table, *, address=False):
        """Decode words and render unknown originals as U+FFFC or their addresses."""
        result = []
        for run in self.mixed.parts:
            if "mark" in run:
                choices = [
                    i
                    for i, s in enumerate(table.rows, 1)
                    if s.ink.digest == run["mark"]
                ]
                if len(choices) != 1:
                    raise ValueError("Drawing not on the page")
                result.append(str(choices[0]) if address else "\ufffc")
            elif run["text"] is not None:
                result.append(run["text"])
            else:
                return None
        return "".join(result)


class Pen:
    def __init__(self, table, *, pictured=True):
        self.ids = alphabet()
        self.pen = inline.Pen(table, ids=self.ids)
        self.n = len(table.rows)
        self.pictured = pictured
        self.active = False
        self.inputs = []
        self.cited = []

    @property
    def closed(self):
        return self.pen.closed

    def observe(self, event):
        """Use the observed marks and stroke boundary, independent of the proposal."""
        if self.closed or len(self.inputs) >= LIMIT:
            raise ValueError("Closed answer")
        port = self.ids.feedback(self.pen.bank, event)
        if event.boundary == "picture":
            if not self.pictured or not self.active:
                raise ValueError("A drawing appeared outside the local font")
            j = self.ids.pictures.index(port)
            self.cited.append((len(self.inputs), j + 1))
            model_id = self.ids.digits[j]
            self.active = False
        elif event.boundary == "word":
            if self.pictured and self.active and port in self.ids.digits[: self.n]:
                raise ValueError("Printed a digit assigned to a drawing")
            word = self.pen.bank.index.joint.alphabet.spelling.bytes(event.surface)
            self.active = word.endswith(b"[")
            model_id = port
        else:
            if port not in surface.STOPS:
                raise ValueError("Invalid termination")
            self.active = False
            model_id = port
        self.inputs.append(model_id)
        self.pen.path.append(event)
        self.pen.feedback.append(port)
        self.pen.closed = port in surface.STOPS
        return model_id

    def step(self, raw, *, before_feedback=None):
        if self.closed or len(self.inputs) >= LIMIT:
            raise ValueError("Closed answer")
        z = project(raw, self.ids, self.n, self.active and self.pictured)
        event = self.pen.propose(z)
        if before_feedback is not None:
            before_feedback(len(self.inputs), event)
        return self.observe(event)

    def finish(self):
        return Reply(
            self.pen.finish(),
            tuple(self.inputs),
            tuple(self.cited),
            "originals" if self.pictured else "digits",
        )


def query(proc, question, table):
    page = library.photograph(proc, table)
    ids = prompt.script(
        proc.tokenizer, [None, None, INSTRUCTION], [page.length, question.length]
    )
    return prompt.Prompt(ids, (page, question))


@torch.inference_mode()
def write(
    net,
    proc,
    question,
    table,
    *,
    delta=None,
    limit=192,
    pictured=True,
    before_feedback=None,
):
    """One full reply. No right answer or identified stage in this interface."""
    if not 1 <= limit <= LIMIT or isinstance(limit, bool) or net.training:
        raise ValueError("Use an evaluation model and a bounded writing budget")
    pen = Pen(table, pictured=pictured)
    pen.ids.check(proc)
    request = query(proc, question, table)
    args, _, _ = prompt.batch(
        net.model, [request], device=net.lm_head.weight.device, pad_left=True
    )
    cache = None
    with delta.apply_to(net.model) if delta is not None else nullcontext():
        for _ in range(limit):
            out = net.model(**args, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            raw = net.lm_head(out.last_hidden_state[:, -1:])[0, 0].float().cpu().numpy()
            code = pen.step(raw, before_feedback=before_feedback)
            if pen.closed:
                break
            value = torch.tensor([[code]], device=net.lm_head.weight.device)
            args = network.next_input(
                args["attention_mask"], args["position_ids"], value
            )
            del out
    return pen.finish()


@torch.inference_mode()
def title(net, proc, question):
    (result,) = ink_writer.write(
        net, [columns.query(proc, question)], limit=columns.MAX_TITLE
    )
    return result
