"""Locate exact glyph intervals with aligned states of the native language model."""

from __future__ import annotations
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import stream_passage_pointer as base
from . import stream_glyph_states as features
from .stream_state_pointer import Selector, ARMS, ABLATIONS

HERE = base.FOLDER / "states"


def restore(arm, pin, device, root=base.ROOT):
    if arm not in ARMS:
        raise ValueError("Unknown observation")
    record = base.asset(root, HERE / f"fit-{arm}.json", pin)
    card = json.loads(record.read_bytes())
    net = Selector(arm)
    if (
        card["version"] != "state/1"
        or card["arm"] != arm
        or card["updates"] != 13575
        or card["dimensions"] != net.dimensions()
        or card["source"]["channels"] != list(features.CHOSEN)
    ):
        raise ValueError("Wrong model for these observations")
    net.load_state_dict(load_file(str(base.asset(root, card["file"], card["weights"]))), strict=True)
    return net.to(device).requires_grad_(False).eval()


def attach(raw, net, alphabet, *, verify=False, capture=None):
    """Extend an optical observation. A question outside the model window stays unanswered."""
    ids, _, initial, _ = raw.page
    if initial is not None:
        raise ValueError("Pass unextended image measurements")
    keys = []
    counts = []
    missing = []
    for i, (q, p) in enumerate(raw.reading):
        try:
            n = len(base.context.partition("native", alphabet, q, p))
        except ValueError as error:
            if str(error) != "Question exceeds the context window":
                raise
            counts.append(0)
            missing.append(i)
        else:
            keys.append(i)
            counts.append(n)
    z = torch.zeros((*ids.shape, features.TOTAL), device=ids.device, dtype=torch.uint8)
    if keys:
        parts = features.evidence(
            alphabet, net, [raw.reading[i] for i in keys], verify=verify, capture=capture
        )
        for i, matrix in zip(keys, parts, strict=True):
            if matrix.size(0) != sum(map(len, raw.reading[i])):
                raise ValueError("One observation per input glyph required")
            z[i, : len(matrix)] = matrix
    return base.Measurement(
        raw.page._replace(attention=z), raw.bank, raw.reading, tuple(counts), tuple(missing)
    )


class Reader(base.Reader):
    @classmethod
    def load(cls, arm, receipt, *, device="cpu", root=base.ROOT, shared=None, eye=None):
        folder = Path(root).resolve()
        layer = restore(arm, receipt, device, folder)
        if eye is None:
            eye = base.OpticalReader.load(base.OPTICAL, device=device, root=folder)
        _, joint = base.lexicon(folder)
        if shared is None:
            model, _ = base.frozen(device, folder)
            return cls(joint, eye, layer, model, joint.alphabet)
        agent, card = shared
        if (
            card != json.loads(base.asset(folder, base.CARD, base.PIN).read_bytes())
            or agent.mode != "dialogue"
            or agent.basis != "direct"
        ):
            raise ValueError("Share the original direct native model")
        instance = cls(joint, eye, layer, agent.model.language, joint.alphabet)
        instance.lock = agent.guard
        return instance

    @torch.inference_mode()
    def observe(self, pairs, *, verify=False, capture=None):
        with self.lock:
            raw = base.measure(pairs, self.eye, "image", verify=verify)
            return attach(raw, self.net, self.alphabet, verify=verify, capture=capture)

    @torch.inference_mode()
    def decide(self, pairs, observations, *, omit=(), observe=None):
        if omit and (len(omit) != 1 or omit[0] not in ABLATIONS or self.arm != "combined"):
            raise ValueError("Only one plane can be left out in the combined comparison")
        name = self.arm + ("-no-" + omit[0] if omit else "")
        z = self.layer(observations.page, observations.bank, omit=omit)
        if observe is not None:
            observe(name, observations, z)
        return [
            None if i in observations.missing else base.output(self.joint, p, pos, prob, other, name)
            for i, ((_, p), (pos, prob, other)) in enumerate(
                zip(pairs, base.decisions(z, observations.page), strict=True)
            )
        ]
