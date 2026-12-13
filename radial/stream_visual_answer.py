"""Read a passage by emitting a physical quotation or select a literal subject in a question.

Text, editable packets and camera crops use the same interface. Unicode projections
are obtained only for canonical rectangles after the address is recovered.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

from .stream_edges import Edges
from .stream_exchange import dumps, loads, MAGIC
from .stream_folio import Folio
from .stream_selection_base import Core, lexicon, CARD, PIN, ROOT
from .stream_selection_input import Palette, as_query, spelling, Query, CELLS, INTERVAL
from .stream_visual_selection import pack, ARMS
from .stream_spot import ink


@dataclass(frozen=True)
class Quotation:
    visual: Folio
    packet: bytes
    edges: bytes
    left: int
    score: float
    next_score: float | None
    source: str
    arm: str

    @property
    def projection(self):
        return self.visual.project()

    def receipt(self):
        return dict(
            arm=self.arm,
            left=self.left,
            right=self.left + len(self.visual),
            source=self.source,
            cells=len(self.visual),
            anonymous=[i for i, g in enumerate(self.visual.cells) if g.text is None],
            sha256=self.visual.fingerprint,
            surface=sha256(self.packet).hexdigest(),
            coordinate=sha256(self.edges).hexdigest(),
            projection=self.projection,
            probability=self.score,
            runner_up=self.next_score,
            stop="edge",
        )


class Optical:
    """Only intensity and pixel equality. Do not even attempt to parse text here."""

    def __init__(self):
        self.ids = {}
        self.rows = [np.zeros(257, dtype="i2")]

    def add(self, g):
        key = (g.width, g.height, g.rgba)
        j = self.ids.get(key)
        if j is None:
            j = len(self.rows)
            self.ids[key] = j
            self.rows.append(np.r_[0, np.round(ink(g) * 1020)].astype("i2"))
        return j

    def query(self, q, p):
        if not len(q) or (p is not None and not len(p)):
            raise ValueError("Empty input")
        n = len(q) + (len(p) if p is not None else 0)
        if n > CELLS:
            raise ValueError("At most 960 cells")
        seq = np.zeros((n, 3), dtype="i4")
        seq[:, 0] = [self.add(g) for g in q.cells + (() if p is None else p.cells)]
        return Query(np.zeros(1, dtype="i4"), seq, len(q))

    def table(self):
        return np.stack(self.rows)


def output(joint, source, prediction, probability, next_score, arm):
    """The decoded coordinate and the original page are the only inputs to the copy."""
    edge, rem = divmod(prediction, INTERVAL)
    packet = Edges(edge, rem + 1).pack()
    answer, errors = Edges.receive(packet)
    if any(errors):
        raise RuntimeError("Coordinate error before output")
    snippet = answer.subset(source)
    wire = dumps(joint.encode(snippet))
    actual = joint.read(loads(wire, joint)).cells
    if snippet.fingerprint != actual.fingerprint or any(
        (g.width, g.height, g.rgba) != (h.width, h.height, h.rgba)
        for g, h in zip(snippet.cells, actual.cells, strict=True)
    ):
        raise RuntimeError("Source and reply differ")
    return Quotation(actual, wire, packet, answer.left, probability, next_score, source.fingerprint, arm)


class Reader:
    def __init__(self, core, codec, joint):
        self.core = core
        self.arm = core.layer.arm
        self.joint = joint
        self.align = spelling(codec)

    @classmethod
    def load(cls, arm, stamp, device="cpu", *, root=ROOT, shared=None):
        codec, joint = lexicon(root)
        core, _ = Core.load(arm, stamp, device, root=root, shared=shared)
        return cls(core, codec, joint)

    def receive(self, value, camera=None):
        if isinstance(value, Folio):
            return value
        if isinstance(value, str):
            return self.joint.alphabet.spelling.render(value.encode())
        if isinstance(value, bytes) and value.startswith(MAGIC):
            return self.joint.read(loads(value, self.joint)).cells
        if camera is None:
            raise ValueError("Attach the native camera to accept unsegmented pictures")
        return camera.see(value).seen.folio

    @torch.inference_mode()
    def many(self, inputs, *, suppress=False, observe=None):
        if not inputs or len(inputs) > 64:
            raise ValueError("Expect 1–64 questions")
        raw = self.arm == "optical"
        storage = Optical() if raw else Palette(self.joint)
        if raw:
            cases = [storage.query(q, p) for q, p in inputs]
        else:
            cases = [
                as_query(self.align, storage, storage.encode(q), () if p is None else storage.encode(p))
                for q, p in inputs
            ]
        view = torch.from_numpy(storage.table()).to(self.core.device)
        tagged = pack(cases).to(self.core.device)
        # Full precision for inference on either device. Keep exact first-index ties.
        scores = self.core(tagged, view, suppress=suppress)
        if not torch.isfinite(scores.amax(-1)).all():
            raise ArithmeticError("No valid visual address")
        probs = scores.softmax(1)
        second = probs.topk(2, dim=-1).values.tolist()
        indices = scores.argmax(-1).tolist()
        results = []
        for (q, p), choice, (a, b) in zip(inputs, indices, second, strict=True):
            if p is not None:
                choice -= INTERVAL * len(q)
            v = output(
                self.joint, q if p is None else p, choice, a, b, "suppressed" if suppress else self.arm
            )
            results.append(v)
        if observe is not None:
            observe(probs)
        return results

    @torch.inference_mode()
    def pooled(self, question, document=None, *, camera=None):
        """Separate decision. Return a winner and a certificate of all tied groups."""
        from .stream_interval_mass import decode, UNIT

        q = self.receive(question, camera)
        p = None if document is None else self.receive(document, camera)
        evidence = q if p is None else p
        first = 0 if p is None else len(q)
        archive = []
        prior = self.many([(q, p)], observe=archive.append)[0]
        scores = archive[0].view(-1, INTERVAL)[first : first + len(evidence)].cpu().numpy()
        best = decode(evidence.cells, scores, prior.left * INTERVAL + len(prior.visual) - 1)
        chosen = output(self.joint, evidence, best.index, best.mass / UNIT, None, self.arm + "-pooled")
        return chosen, best.receipt()

    def select(self, question, document=None, *, camera=None):
        q = self.receive(question, camera)
        p = None if document is None else self.receive(document, camera)
        return self.many([(q, p)])[0]


def export(result, directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    (path / "answer.eqg").write_bytes(result.packet)
    (path / "interval.bin").write_bytes(result.edges)
    for i, png in enumerate(result.visual.pages()):
        name = "answer.png" if not i else f"answer-{i+1}.png"
        (path / name).write_bytes(png)
    result.visual.canvas().save(path / "preview.png")
    (path / "details.json").write_text(
        json.dumps(result.receipt(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--receipt", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pool", action="store_true", help="Sum probabilities of identical intervals")
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument("--question")
    a.add_argument("--question-file", type=Path)
    b = p.add_mutually_exclusive_group(required=True)
    b.add_argument("--document")
    b.add_argument("--document-file", type=Path)
    b.add_argument("--title", action="store_true")
    x = p.parse_args()
    torch.set_num_threads(1)

    def take(path, text):
        if path is None:
            return text
        if path.suffix.lower() == ".txt":
            return path.read_text(encoding="utf-8")
        return path.read_bytes()

    q = take(x.question_file, x.question)
    d = take(x.document_file, x.document)
    camera = None
    try:
        if any(isinstance(w, bytes) and not w.startswith(MAGIC) for w in [q, d]):
            from .stream_unified import Model

            camera, card = Model.load(
                ROOT / CARD, device="cpu", expected=PIN, books=True, with_shelf=False
            )
        attach = (camera, card) if camera and x.arm != "optical" else None
        layer = Reader.load(x.arm, x.receipt, shared=attach)
        if x.pool:
            result, certificate = layer.pooled(q, d, camera=camera)
            x.out.mkdir(parents=True, exist_ok=True)
            (x.out / "pooling.json").write_text(json.dumps(certificate, indent=2) + "\n")
        else:
            result = layer.select(q, d, camera=camera)
        export(result, x.out)
        print(json.dumps(result.receipt(), ensure_ascii=False))
    finally:
        if camera is not None:
            camera.close()


if __name__ == "__main__":
    main()
