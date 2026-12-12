"""Separate visual comparison from the sense of a model's embedding axes."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json

import torch
from safetensors.torch import load_file

from .stream_interleaved import Occurrences
from .stream_mix_decode import Prompt
from .stream_mixed_writer import Writer, Answer, Replay, prepare, realize, HERE, file_hash
from .stream_atlas import measure, StrokeEncoder

FIT = "evidence/stream-v1/handwriting/fit.json"
FIT_PIN = "8409055fbe73c45cdd5ef2c2def9de4ffe5a5929059e8eab67332acff6ee46cd"


@dataclass
class Matched(Occurrences):
    matches: torch.Tensor

    def cues(self):
        return Occurrences(self.index, self.present, self.objects, self.matches).cues()


def joined(records, device, old, new):
    if old.ndim != 2 or old.shape != new.shape or old.device != new.device or old.dtype != new.dtype:
        raise ValueError("Need two descriptors of each drawing")
    p = Prompt.from_bound(records, device, torch.cat((old, new), dim=-1))
    occ = p.occurrences
    first, second = occ.features.chunk(2, -1)
    return Prompt(
        p.tokens,
        p.lengths,
        Matched(occ.index, occ.present, occ.objects, first.contiguous(), second.contiguous()),
    )


def second(device, root=HERE):
    root = Path(root).resolve()
    manifest = root / FIT
    if file_hash(manifest) != FIT_PIN:
        raise ValueError("Unrecognized practice state")
    r = json.loads(manifest.read_bytes())
    z = r["arms"][r["selected"]]
    path = (root / z["path"]).resolve()
    if not path.is_relative_to(root) or file_hash(path) != z["sha"]:
        raise ValueError("Unrecognized comparison weights")
    m = StrokeEncoder("small").requires_grad_(False)
    m.load_state_dict(load_file(str(path)), strict=True)
    if sum(p.numel() for p in m.parameters()) != z["n_weights"]:
        raise ValueError("Unexpected encoder size")
    return m.to(device).eval()


class AffinityWriter(Writer):
    @classmethod
    def attach(cls, agent, card, expected, *, root=HERE):
        attached = super().attach(agent, card, expected, root=root)
        attached.metric = second(attached.decoder.device, root)
        return attached

    @torch.inference_mode()
    def __call__(self, value, question=None, *, limit=48, hide=False, edit=None, notify=None):
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1024:
            raise ValueError("Invalid response budget")
        with self.guard:
            e = prepare(self.joint, value, question)
            q = e.bind(self.joint)
            if len(q.prompt) + limit - 1 > self.decoder.net.cfg.context:
                raise ValueError("Insufficient context")
            a, x = measure(self.reader.model, e.images, self.reader.views)
            b, y = measure(self.metric, e.images, self.reader.views)
            if not (x == y).all():
                raise ValueError("Inconsistent optical masks")
            prompt = joined([q], self.decoder.device, a, b)
            log = Replay(self.joint, e.images, notify)
            (ids,) = self.decoder.generate(
                prompt, limit=limit, field=True, hide=hide, edit=edit, wire=log.echo, observe=log.observe
            )
            if tuple(r.action for r in log.state) != ids:
                raise RuntimeError("Action log mismatch")
            result = realize(self.joint, e.images, ids)
            return Answer(
                result,
                e.images,
                q.prompt,
                q.positions,
                tuple(log.state),
                e.inputs,
                tuple(map(bool, x)),
                hide,
                edit is not None,
            )
