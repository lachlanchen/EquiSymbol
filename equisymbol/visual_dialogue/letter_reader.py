"""Use the same language model and rendered question for a local visual alphabet."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import torch

from radial.stream_folio import png
from . import temporary_letters as rule
from . import ink, ink_slots, picture_memory, prompt, reading, reading_field
from . import exchange

MAXIMUM = 1280
PRINT = 384
SAY = (
    "In the first image, red squares stand for missing words in a passage. "
    "Each square has a different capital letter. "
    "Which square replaces the answer to the question?"
)
ASK = "Read the question in the second image."


def instruction(n, line):
    ending = "Answer with just one letter from " + ", ".join(rule.ALPHABET[:n]) + "."
    q = ASK if line is None else "Question: " + line
    return "\n".join((SAY, q, ending))


@dataclass(frozen=True)
class Question:
    material: reading.Input
    line: str | None
    view: prompt.Plane | None

    @classmethod
    def make(cls, reader, q, visual=False):
        item = reader.inspect(q)
        line = None if visual else item.lexical(reader.proc.tokenizer)
        view = (
            None
            if line is not None
            else reading_field.plane(reader.proc, item.picture(), PRINT)
        )
        return cls(item, line, view)

    def request(self, proc, n, page):
        views = (page,) if self.view is None else (page, self.view)
        stages = [None] * len(views) + [instruction(n, self.line)]
        ids = prompt.script(proc.tokenizer, stages, [p.length for p in views])
        return prompt.Prompt(ids, views)


@dataclass
class Evidence:
    """The original page and its measurements on just one question."""

    page: rule.Page
    question: Question
    observations: list

    @property
    def scores(self):
        return [v["letters"] for v in self.observations]

    def export(self, method="cycle", *, summary=False):
        decision = rule.integrate(self.scores, method)
        result, command, reply, pic = rule.surface_record(self.page, decision)
        files = {"answer.eqg": reply.payload}
        if command:
            files.update({"command.eqg": command.payload, "answer.png": pic})
        if not summary:
            files["page.png"] = png(self.page.original)
            files["question.png"] = png(self.question.material.picture())
            for shift in range(decision.views):
                files[f"reading-{shift}.png"] = png(self.page.print(shift))
        meta = dict(
            format="temporary-letters/1",
            question="picture" if self.question.line is None else "typed",
            detector=rule.DETECTOR,
            sites=[s.box for s in self.page.sites],
            tags=self.page.boxes,
            measurements=self.observations[: decision.views],
            output=result,
            files={k: sha256(v).hexdigest() for k, v in files.items()},
        )
        return meta, files

    def save(self, folder, method="cycle"):
        meta, files = self.export(method)
        exchange.save(folder, meta, files)
        return meta


class Reader:
    """Attach one small CPU locator to an open 8B reader. No keyword routing."""

    def __init__(self, owner, detector=None):
        if owner.net.training:
            raise ValueError("Use a frozen language backbone")
        self.owner = owner
        self.detector = (
            ink_slots.LineNet.restore(expected=rule.DETECTOR)
            if detector is None
            else detector
        )
        ids = []
        for c in rule.ALPHABET:
            x = owner.proc.tokenizer.encode(c, add_special_tokens=False)
            if len(x) != 1 or not 0 <= x[0] < prompt.PAD or x[0] in ids:
                raise ValueError("Incompatible label vocabulary")
            ids.append(x[0])
        self.labels = tuple(ids)

    def find(self, image):
        return rule.Page.read(image, self.detector)

    @torch.inference_mode()
    def observe(self, page, questions, method="cycle"):
        """Only the common page is shared. Each question starts at the page boundary."""
        n = len(page.sites)
        if not 1 <= len(questions) <= 4:
            raise ValueError("Use one to four separate questions")
        out = [Evidence(page, q, []) for q in questions]
        with self.owner.lock:
            model = self.owner.net
            proc = self.owner.proc
            for j in range(rule.budget(n, method)):
                paper = page.print(j)
                sha = ink.visual_hash(paper)
                plane = reading_field.plane(proc, paper, MAXIMUM)
                tasks = [q.request(proc, n, plane) for q in questions]
                memory = picture_memory.PictureMemory(model, tasks[0])
                for task, record in zip(tasks, out, strict=True):
                    logits = memory.read([task]).logits[0]
                    if not torch.isfinite(logits).all():
                        raise ArithmeticError("Invalid logits")
                    record.observations.append(
                        dict(
                            shift=j,
                            rgb=sha,
                            positions=len(task.ids),
                            grid=reading_field.shape(plane),
                            prefix=memory.size,
                            cache_bytes=memory.bytes,
                            full_first=int(logits.argmax()),
                            letters=logits[list(self.labels[:n])].tolist(),
                        )
                    )
                del memory
        return out

    def ask(self, question, *, page, method="cycle", visual=False):
        with self.owner.lock:
            raw = (
                page if hasattr(page, "convert") else self.owner.inspect(page).picture()
            )
            source = self.find(raw)
            q = Question.make(self.owner, question, visual)
            return self.observe(source, [q], method)[0]
