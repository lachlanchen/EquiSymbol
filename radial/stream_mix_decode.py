"""Batch prefill, exact per-example action boundaries and visible readout."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from .stream_codec import END, PAD, V
from .stream_interleaved import Occurrences
from .stream_local_words import PICTURES


@dataclass
class Prompt:
    tokens: torch.Tensor
    lengths: torch.Tensor
    occurrences: Occurrences | None

    @classmethod
    def from_bound(cls, records, device, bank=None):
        lengths = [len(x.prompt) for x in records]
        if not records or not min(lengths):
            raise ValueError("Expected nonempty prompts")
        data = np.full((len(records), max(lengths)), PAD, dtype=np.int64)
        for i, r in enumerate(records):
            data[i, : lengths[i]] = r.prompt
        stream = torch.from_numpy(data).to(device)
        lens = torch.tensor(lengths, device=device)
        positions = [r.positions for r in records]
        count = max(map(len, positions))
        if bank is None:
            if count:
                raise ValueError("Handles cannot stand in for unbound pictures")
            return cls(stream, lens, None)
        if bank.ndim != 2 or not 1 <= count <= PICTURES:
            raise ValueError("Need a bank of features for visual requests")
        times = np.zeros((len(records), count), dtype=np.int64)
        objects = np.zeros_like(times)
        mapping = np.zeros((len(records), max(len(r.objects) for r in records)), dtype=np.int64)
        for i, (p, r) in enumerate(zip(positions, records, strict=True)):
            if not p or min(p) <= 0:
                raise ValueError("Missing visual object")
            times[i, : len(p)] = p
            local = data[i, list(p)] - V
            if min(local) < 0 or max(local) >= len(r.objects) or len(set(local)) != len(r.objects):
                raise ValueError("Unknown image in the question")
            if min(r.objects) < 0 or max(r.objects) >= len(bank):
                raise ValueError("Image exceeds the original bank")
            objects[i, : len(p)] = local
            mapping[i, : len(r.objects)] = r.objects
        pos = torch.from_numpy(times).to(device)
        slot = torch.from_numpy(objects).to(device)
        features = bank[torch.from_numpy(mapping).to(bank.device)].to(device)
        return cls(stream, lens, Occurrences(pos, pos > 0, slot, features))


class Decoder:
    """One free-running right-padded batch. Never receives answer positions."""

    def __init__(self, network, adapter, table=None):
        if network.training or adapter.training:
            raise ValueError("Use evaluation weights")
        self.net = network
        self.adapter = adapter
        with torch.no_grad():
            self.table = network.dic().detach() if table is None else table.detach()
        self.device = self.table.device

    @torch.inference_mode()
    def generate(self, prompt, limit=48, *, field=True, hide=False, observe=None, edit=None, wire=None):
        """A wire hook must restore *the same* action. Only a field edit may alter a choice."""
        ids = prompt.tokens
        lengths = prompt.lengths
        occ = prompt.occurrences
        if hide:
            if occ is None:
                raise ValueError("Use a visual adapter for ablation")
            occ = occ.hide()
        eyes = self.adapter.eyes
        if (eyes is None) != (occ is None):
            raise ValueError("Inconsistent adapter and prompt")
        if edit is not None and (not field or occ is None):
            raise ValueError("Only image coordinates support an edit")
        if limit < 1 or ids.size(1) + limit - 1 > self.net.cfg.context:
            raise ValueError("No room for the requested response")
        cache = {}
        a = self.adapter
        images = eyes.embed(occ.features) if occ is not None else None
        h = a.states(self.net, self.table, ids, occ, cache=cache, images=images)
        keys = a.keys(h, occ, use_field=field)
        batch = torch.arange(len(ids), device=ids.device)
        value = h[batch, lengths - 1]
        visible = torch.arange(ids.size(1) + limit, device=ids.device)
        visible = ((visible[None, :] < lengths[:, None]) | (visible[None, :] >= ids.size(1)))[
            :, None, None
        ]
        ended = torch.zeros_like(lengths, dtype=torch.bool)
        answers = []
        for t in range(limit):
            change = None if edit is None else lambda f: edit(t, keys, f)
            step = a.score(self.table, value, keys, edit=change)
            action, logp = step.best()
            if observe is not None:
                observe(t, keys, step, action, logp)
            chosen = torch.where(ended, END, action)
            if wire is not None:
                echoed = wire(t, chosen.clone(), ended.clone())
                if echoed.dtype != chosen.dtype or not torch.equal(chosen, echoed):
                    raise ValueError("Glyph transmission changed the predicted action")
                chosen = echoed
            answers.append(torch.stack((chosen, torch.isfinite(logp).long()), 1))
            ended = ended | (chosen == END)
            # Periodic synchronization amortizes PCIe traffic for batched generation.
            if t + 1 == limit or (len(ids) == 1 or t % 4 == 3) and torch.all(ended):
                break
            value = a.states(
                self.net,
                self.table,
                chosen[:, None],
                occ,
                cache=cache,
                steps=lengths + t,
                visible=visible[:, :, :, : ids.size(1) + t + 1],
                images=images,
            )[:, 0]
        rows = torch.stack(answers, 1).cpu().numpy()
        out = []
        for r in rows:
            seq = []
            for k, valid in r:
                if not valid:
                    raise ArithmeticError("Nonfinite reply")
                seq.append(int(k))
                if k == END:
                    break
            out.append(tuple(seq))
        return out
