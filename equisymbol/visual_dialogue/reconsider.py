"""Three ways of reading a page and a policy for taking at most two of them."""

from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter
import torch

from . import (
    answer_region as r,
    print_location,
    regional_evidence,
    reading_field as field,
    prompt,
    ink_writer,
    reading,
    ink,
    change_observations as obs,
    surface,
)
from .shared_reader import SUFFIX

ROLE = "The first image is the source. The second is an enlarged detail of the source. Read the request in the last image and answer it using the source."
VIEWS = ("first", "detail", "local")
LIMIT = 32


def printed(question):
    text = prompt.drawable(question) + SUFFIX
    if not question.strip() or not ink.supported(text):
        raise ValueError("Unprintable question")
    q = reading.take(text)
    if q.spelling() != text:
        raise ValueError("The visible request differs")
    return q.picture()


def expanded(tok, planes):
    """The tokenizer handles the three image role markers. No lexical user data."""
    content = [dict(type="image") for _ in planes] + [dict(type="text", text=ROLE)]
    rendered = tok.apply_chat_template(
        [dict(role="user", content=content)], tokenize=False, add_generation_prompt=True
    )
    ids = tok.encode(rendered, add_special_tokens=False)
    if len(planes) != 3 or ids.count(prompt.IMAGE_ID) != 3:
        raise ValueError("Expected three image spans")
    lengths = iter(plane.length for plane in planes)
    tokens = []
    for x in ids:
        tokens += [x] * (next(lengths) if x == prompt.IMAGE_ID else 1)
    return tuple(tokens)


def picture(proc, question):
    return prompt.Plane.prepare(proc, question, prompt.ASK)


def make(proc, page, plane, name, evidence=None):
    if name == "local":
        overview = field.plane(proc, page, 512)
        extra = field.plane(proc, page.crop(evidence.crop), 512)
        planes = (overview, extra, plane)
        ids = expanded(proc.tokenizer, planes)
    elif name in ("first", "detail"):
        planes = (field.plane(proc, page, 512 if name == "first" else 2048), plane)
        ids = prompt.script(
            proc.tokenizer, prompt.roles(None, True, True), [v.length for v in planes]
        )
    else:
        raise ValueError(name)
    return prompt.Prompt(ids, planes)


def uncertainty(logits):
    legal = torch.cat(
        [logits[:, : surface.CONTENT], logits[:, list(surface.STOPS)]], dim=-1
    )
    log = legal.log_softmax(-1)
    p = log.exp()
    best = log.topk(2, dim=-1).values
    return torch.stack(
        [best[0, 0].exp(), best[0, 0] - best[0, 1], -(p * log).sum(), p[:, -2:].sum()]
    )


def clock():
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return perf_counter()


@dataclass
class Impression:
    answer: object
    request: object
    seconds: float
    path: list
    tape: object
    name: str

    def point(self, model, search, page, question):
        if self.name != "first":
            raise ValueError("The address precedes both alternatives")
        shape = field.shape(self.request.planes[0])
        raw = field.project(self.tape)[0].cpu().numpy()
        x = print_location.raw(model, regional_evidence.prepare(raw, shape), shape)
        edges = print_location.edges(x, shape)
        bank = search.inspect(page)
        return obs.Evidence.pick(
            bank, edges, shape, question, self.request.planes[-1].length
        )

    def describe(self, search, e):
        cue = search.query(self.answer.displayed.ink)
        return dict(
            answer=self.answer.record(),
            grids=[list(field.shape(p)) for p in self.request.planes],
            sites=len(self.request.ids),
            path=self.path,
            decisions=obs.response(self.path, self.answer),
            full=e.match(cue),
            blank=e.match(None),
            used=cue is not None,
            reading_s=self.seconds,
        )


def inspect(net, req, name, start):
    with ExitStack() as hooks:
        tape = (
            hooks.enter_context(
                field.observe(net, r.FirstFrame(req.ids, req.planes[:1]))
            )
            if name == "first"
            else None
        )
        measures = []

        def step(t, values):
            if t == 0:
                hooks.close()
            measures.append(uncertainty(values))

        (answer,) = ink_writer.write(net, [req], limit=LIMIT, inspect=step)
    path = torch.stack(measures).cpu().tolist()
    return Impression(answer, req, clock() - start, path, tape, name)


@dataclass
class Decision:
    action: str
    value: dict
    accepted: bool
    after: float | None
    choose_s: float
    check_s: float

    def record(self):
        return dict(
            action=self.action,
            values=self.value,
            accept=self.accepted,
            revision=self.after,
            choose_s=self.choose_s,
            check_s=self.check_s,
            final=self.action if self.accepted else "first",
        )


def benefit(row, policy, variant):
    a = clock()
    choice, values = policy.choose(row, variant)
    return Decision(choice, values, False, None, clock() - a, 0.0)


def confirm(row, decision, policy, variant):
    if decision.action != "first":
        a = clock()
        decision.accepted, decision.after = policy.check(row, decision.action, variant)
        decision.check_s = clock() - a
    return decision.record()


class Reader:
    """Input two unlabelled pictures. Ask the policy before building the second view."""

    def __init__(self, reader, finder):
        from equisymbol.quote_print import Reader as Address

        self.reader = reader
        self.eye = Address(reader)
        self.finder = finder
        self.search = finder.net

    @classmethod
    def restore(cls, reader):
        from equisymbol.find_print import Finder

        return cls(reader, Finder.load(str(reader.net.device)))

    def exposure(self, page, ask, action, evidence=None):
        t = clock()
        req = make(self.reader.proc, page, ask, action, evidence)
        return inspect(self.reader.net, req, action, t)

    @torch.inference_mode()
    def direct(self, page, question, name="detail"):
        if name not in ("first", "detail"):
            raise ValueError("A direct reading requires one photograph")
        with self.reader.lock:
            ask = picture(self.reader.proc, question)
            return self.exposure(page, ask, name)

    @torch.inference_mode()
    def read(self, page, question, *, policy=None, variant="full", reverse=False):
        with self.reader.lock:
            t = clock()
            ask = picture(self.reader.proc, question)
            qtime = clock() - t
            eye = self.exposure(page, ask, "first")
            start = clock()
            e = eye.point(self.eye.net, self.search, page, question)
            out = dict(
                features=e.features,
                box=e.space.boxes[e.top].tolist(),
                crop=e.crop,
                question_s=qtime,
                first=eye.describe(self.search, e),
            )
            out["observe_s"] = clock() - start
            replies = dict(first=eye.answer)
            del eye
            if policy is None:
                actions = ("local", "detail") if reverse else ("detail", "local")
            else:
                d = benefit(out, policy, variant)
                actions = () if d.action == "first" else (d.action,)
            for name in actions:
                second = self.exposure(page, ask, name, e)
                now = clock()
                out[name] = second.describe(self.search, e)
                out[name]["match_s"] = clock() - now
                replies[name] = second.answer
                del second
            if policy is not None:
                out["choice"] = confirm(out, d, policy, variant)
            out["total_s"] = clock() - t
            return out, replies
