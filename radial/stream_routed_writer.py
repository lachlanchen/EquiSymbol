"""Causal visual matching for native input and output streams.

A drawing can have a local address without a Unicode reading. The matcher
compares visible prefixes only. The language model still decides when to
return ink and which image occurrence to select.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .stream_atlas import measure
from .stream_brush import tile
from .stream_compact_words import PackedWords, VISUAL, INT8, CARD
from .stream_match_aligned import prompt
from .stream_match_router import Router, mix
from .stream_mixed_writer import Answer, Replay, Writer, prepare, realize, HERE, Model, loads, AGENT
from .stream_visual_match import InkStem

NATIVE = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"
PRIOR = Path(".local/stream-v1/handwriting/pairing")
STEM = "bbbbfe4f625e0676ebd83465605b65ee613226ae66320cfae4e330c7ab67a1cc"
ROUTER = "1592f76a0892b3e69201a04cbd65a1b6abede7f714832a3fba8f5259a0db3771"


def optical(stem, folio, device):
    tiles = []
    for glyph in folio.cells:
        z = tile(glyph.original())
        tiles.append(np.zeros((48, 48), dtype=np.uint8) if z is None else z)
    if not tiles:
        raise ValueError("Expected at least one visible slot")
    return stem(torch.from_numpy(np.stack(tiles)).to(device))


def evidence(memory):
    """For each image occurrence, identify the strongest earlier comparison.

    The final alternative is always the null choice. No labels are used to
    calculate the probabilities and the trace does not mutate the decoder.
    """
    p, r, w = memory.components()
    z = mix(p, r, w)
    winner = z[0].argmax(-1)
    null = z.size(-1) - 1
    share, miss, maximum = torch.stack((w[0], z[0, :, -1], z[0].amax(-1))).tolist()
    return tuple(
        dict(
            occurrence=i,
            brush=share[i],
            no_match=miss[i],
            strongest=None if j == null else j,
            probability=maximum[i],
        )
        for i, j in enumerate(winner.tolist())
    )


@dataclass(frozen=True)
class RoutedAnswer(Answer):
    matches: tuple[dict, ...]

    def receipt(self, *, full=False):
        doc = super().receipt(full=full)
        doc.update(
            generator="EquiSymbol mixed · two visual encoders",
            router=ROUTER,
            stem=STEM,
            visual_matches=self.matches,
        )
        return doc


class RoutedWriter(Writer):
    @classmethod
    def attach(cls, agent, card, expected=VISUAL, *, root=HERE):
        if expected != VISUAL:
            raise ValueError("Use the verified native visual adapter")
        with agent.guard:
            if agent.basis == "int8":
                base = PackedWords.attach(agent, card, expected, root=root)
            else:
                base = Writer.attach(agent, card, expected, root=root)
            local = Path(root).resolve() / PRIOR
            device = base.decoder.device
            stem = InkStem.load(local / "brush.safetensors", STEM, device)
            gate = Router.load(local / "routing" / "router.safetensors", ROUTER, device)
            return cls(base, stem, gate)

    def __init__(self, base, stem, gate):
        self.guard, self.joint, self.reader, self.decoder = (
            base.guard,
            base.joint,
            base.reader,
            base.decoder,
        )
        self.stem, self.gate = stem, gate

    @torch.inference_mode()
    def __call__(self, value, question=None, *, limit=48, hide=False, edit=None, notify=None):
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1024:
            raise ValueError("Select a budget from 1 to 1024 actions")
        with self.guard:
            e = prepare(self.joint, value, question)
            record = e.bind(self.joint)
            if len(record.prompt) + limit - 1 > self.decoder.net.cfg.context:
                raise ValueError("Request and output exceed the context")
            left, ink = measure(self.reader.model, e.images, self.reader.views)
            left.masked_fill_(~torch.from_numpy(ink).to(left.device)[:, None], 0)
            right = optical(self.stem, e.images, left.device)
            batch = prompt([record], self.decoder.device, left, right, self.gate)
            trace = evidence(batch.occurrences)
            log = Replay(self.joint, e.images, notify)
            (actions,) = self.decoder.generate(
                batch, limit=limit, field=True, hide=hide, edit=edit, observe=log.observe, wire=log.echo
            )
            if tuple(x.action for x in log.state) != actions:
                raise RuntimeError("Emitted actions differ from the feedback trace")
            return RoutedAnswer(
                realize(self.joint, e.images, actions),
                e.images,
                record.prompt,
                record.positions,
                tuple(log.state),
                e.inputs,
                tuple(map(bool, ink)),
                hide,
                edit is not None,
                trace,
            )


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="An ordered .eqg or a page image")
    query = p.add_mutually_exclusive_group()
    query.add_argument("--ask")
    query.add_argument("--query-ink", type=Path, help="Question .eqg with its own anonymous drawings")
    p.add_argument("--limit", type=int, default=48)
    p.add_argument("--int8", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, card = Model.load(
        HERE / (CARD if a.int8 else AGENT),
        expected=INT8 if a.int8 else NATIVE,
        basis="int8" if a.int8 else "direct",
        device="cpu",
        books=True,
        with_shelf=False,
    )
    try:
        writer = RoutedWriter.attach(model, card)
        b = a.input.read_bytes()
        if a.input.suffix.lower() == ".eqg":
            words = loads(a.query_ink.read_bytes(), model.joint) if a.query_ink else a.ask
            answer = writer(loads(b, model.joint), words, limit=a.limit)
        else:
            if a.query_ink:
                source = model.see(b)
                from .stream_book_camera import Plate
                from .stream_mixed_writer import plate_source

                cells = (
                    plate_source(source.seen, model.joint.alphabet.spelling, None)
                    if isinstance(source.seen, Plate)
                    else source.seen.folio
                )
                answer = writer(cells, loads(a.query_ink.read_bytes(), model.joint), limit=a.limit)
            else:
                answer = writer.answer(model.see(b, a.ask), limit=a.limit)
        answer.write(a.out, model.joint)
        print(
            json.dumps(
                dict(
                    stop=answer.result.stop,
                    images=len(answer.result.addresses),
                    output=answer.visual.fingerprint,
                    text=answer.projection,
                ),
                ensure_ascii=False,
            )
        )
    finally:
        model.close()


if __name__ == "__main__":
    cli()
