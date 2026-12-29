"""Optional transcription from neighboring rows. Never retouch a source mark."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file
from . import answer, neighbors as n, runtime


@dataclass(frozen=True)
class Reply(runtime.Reply):
    original: str
    policy: str
    weights: str
    alternatives: tuple

    def export(self, *, full=True):
        package = super().export(full=full)
        package.record.update(
            readback_kind="optical alternatives scored with neighboring marks",
            isolated_readback=self.original,
            reading_pass=self.policy,
            neighbor_model=self.weights,
            choices=list(self.alternatives),
        )
        return package


def estimate(eye, source, question, marks):
    field = answer.readout(eye.model, marks, question.view.marks)
    if not np.isfinite(field).all():
        raise ArithmeticError("Non-finite source evidence")
    sites = tuple(map(int, answer.select(field, False)["grid"]))
    stop = "complete" if sites else ("empty" if len(marks) else "no_marks")
    cells = source.take(sites)
    optical = eye.camera.cells([runtime.matte(c.original()) for c in cells.cells])
    text = "".join(eye.labels[int(i)] for i in optical[:, 0])
    reply = runtime.Reply(source, question, field, sites, stop, text, 0.0)
    return reply, optical


def transcribe(labels, reply, reading, key, policy, time):
    names = reading.labels
    rows = reading.corrected
    text = []
    alternatives = []
    for k, site in enumerate(reply.sites):
        one = rows[site]
        chosen = int(names[site])
        text.append(labels[chosen] if chosen >= 0 else reply.text[k])
        alternatives.append(
            dict(
                site=int(site),
                selected=chosen if chosen >= 0 else None,
                optical=reply.text[k],
                choices=[
                    dict(index=int(idx), character=labels[int(idx)], weight=float(p))
                    for idx, p in zip(one[: n.K], one[n.K : 2 * n.K])
                    if idx >= 0
                ],
            )
        )
    return Reply(
        reply.source,
        reply.question,
        reply.posterior,
        reply.sites,
        reply.stop,
        "".join(text),
        time,
        reply.text,
        policy,
        key,
        tuple(alternatives),
    )


class Reader(runtime.Reader):
    """Reuse a verified base reader. Keep its camera and question encoder intact."""

    def __init__(self, base, model, key, *, policy):
        if policy not in ("transcribe", "reread"):
            raise ValueError("Choose transcribe or reread")
        super().__init__(base.camera, base.model, base.shapes, base.labels, base.stamp)
        self.lock = base.lock
        self.correction = model.eval().requires_grad_(False)
        self.correction_id = key
        self.policy = policy

    @classmethod
    def attach(cls, base, path, *, sha256, base_sha256, policy):
        if base_sha256 != base.stamp or not sha256 or len(sha256) != 64:
            raise ValueError("Wrong page or transcription release")
        target = runtime.checked(Path(path), sha256)
        model = n.Context()
        model.load_state_dict(load_file(target), strict=True)
        return cls(base, model.to(base.camera.device), sha256, policy=policy)

    @classmethod
    def load(cls, folder=runtime.HOME, *, device="cpu", pin, weights, sha256, policy):
        base = runtime.Reader.load(folder, device=device, pin=pin)
        return cls.attach(base, weights, sha256=sha256, base_sha256=pin, policy=policy)

    @property
    def about(self):
        base = super().about
        extra = sum(p.numel() for p in self.correction.parameters())
        return dict(
            base,
            parameters=base["parameters"] + extra,
            neighbor_parameters=extra,
            reading_pass=self.policy,
            neighbor_model=self.correction_id,
        )

    @torch.inference_mode()
    def ask(self, question, *, page):
        start = perf_counter()
        with self.lock:
            src = self.page(page)
            q = self.question(question)
            rows = src.view.marks
            correction = n.read(self.correction, self.model.prior.directions, rows)
            inputs = correction.corrected if self.policy == "reread" else rows
            reply, _ = estimate(self, src, q, inputs)
            return transcribe(
                self.labels,
                reply,
                correction,
                self.correction_id,
                self.policy,
                perf_counter() - start,
            )
