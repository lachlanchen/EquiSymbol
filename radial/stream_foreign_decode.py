"""Batched mixed sequences in the frozen partner's text vocabulary."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from .stream_foreign_words import CONTEXT, FIRST
from .stream_interleaved import Occurrences
from .stream_local_words import PICTURES
from .stream_partner import CONTENT, CLOSE, STOPS


@dataclass
class Request:
    ids: torch.Tensor
    length: torch.Tensor
    local: Occurrences
    prefix: bool
    owner: torch.Tensor | None = None
    index: torch.Tensor | None = None
    target: torch.Tensor | None = None
    terms: torch.Tensor | None = None

    @classmethod
    def batch(cls, records, bank, device, *, supervised=False):
        """Never attach answer tokens without explicit supervision."""
        if not records or bank.ndim != 2:
            raise ValueError("missing visual inputs")
        b = len(records)
        lengths = [len(x.prompt) for x in records]
        texts = [x.prompt + x.target[:-1] if supervised else x.prompt for x in records]
        sizes = [len(x) for x in texts]
        m = max(sum(i >= FIRST for i in x.prompt) for x in records)
        if not 1 <= m <= PICTURES or max(sizes) > CONTEXT or min(lengths) < 2:
            raise ValueError("outside capacity")
        memories = np.zeros((b, max(len(x.objects) for x in records)), dtype="i8")
        ids = np.zeros((b, max(sizes)), dtype="i8")
        times = np.zeros((b, m), dtype="i8")
        objects = np.zeros_like(times)
        owner = []
        index = []
        target = []
        terms = []
        for ix, (rec, values, size) in enumerate(zip(records, texts, sizes, strict=True)):
            ids[ix, :size] = values
            pos = np.flatnonzero(ids[ix, : lengths[ix]] >= FIRST)
            count = len(pos)
            local = ids[ix, pos] - FIRST
            if (
                not count
                or not pos[0]
                or set(local) != set(range(len(rec.objects)))
                or min(rec.objects) < 0
                or max(rec.objects) >= len(bank)
                or len(set(rec.objects)) != len(rec.objects)
            ):
                raise ValueError("invalid picture binding")
            times[ix, :count] = pos
            objects[ix, :count] = local
            memories[ix, : len(rec.objects)] = rec.objects
            if supervised:
                if (
                    not rec.target
                    or rec.target[-1] != CLOSE
                    or any(
                        not (0 <= v < CONTENT or FIRST <= v < FIRST + len(rec.objects))
                        for v in rec.target[:-1]
                    )
                ):
                    raise ValueError("wrong targets")
                index.extend(range(lengths[ix] - 1, size))
                owner.extend([ix] * len(rec.target))
                target.extend(rec.target)
                terms.append(len(rec.target))

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.long, device=device)

        positions = tensor(times)
        vectors = bank[torch.from_numpy(memories).to(bank.device)].to(device)
        occ = Occurrences(positions, positions > 0, tensor(objects), vectors)
        return cls(
            tensor(ids),
            tensor(lengths),
            occ,
            not supervised,
            *((tensor(owner), tensor(index), tensor(target), tensor(terms)) if supervised else ()),
        )

    def loss(self, language, adapter, *, details=False, use_field=False):
        if self.prefix:
            raise ValueError("need a complete answer")
        z = adapter.states(language, self.ids, self.local)
        keys = adapter.keys(z, self.local, use_field=use_field)
        step = adapter.score(language, z[self.owner, self.index], keys, owner=self.owner)
        losses = step.loss(self.target)
        values = (
            z.new_zeros(len(self.ids), dtype=losses.dtype).scatter_add_(0, self.owner, losses)
            / self.terms
        )
        if details:
            return values, losses, step.best()
        return values


class Decoder:
    def __init__(self, language, reader):
        if reader.training or language.training:
            raise ValueError("expected evaluation weights")
        self.language = language
        self.reader = reader
        self.device = language.embed_tokens.weight.device

    @torch.inference_mode()
    def generate(
        self,
        request,
        limit=64,
        *,
        hide=False,
        noid=False,
        field=True,
        observe=None,
        edit=None,
        wire=None,
    ):
        if not request.prefix or edit is not None and (not field or self.reader.handles):
            raise ValueError("need source-only input and valid image edit")
        ids = request.ids
        if not 1 <= limit <= CONTEXT - ids.size(1) + 1:
            raise ValueError("insufficient context")
        local = request.local.hide() if hide else request.local
        length = request.length
        cache = {}
        decoder = self.reader
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            images = decoder.embed(local.features, noid=noid)
            initial = decoder.states(self.language, ids, local, cache=cache, images=images)
            keys = decoder.keys(initial, local, use_field=field)
            value = initial[torch.arange(len(ids), device=self.device), length - 1]
            index = torch.arange(ids.size(1) + limit, device=ids.device)
            visibility = ((index[None, :] < length[:, None]) | (index[None, :] >= ids.size(1)))[
                :, None, None
            ]
            answers = []
            ended = torch.zeros_like(length, dtype=torch.bool)
            for t in range(limit):
                adjust = None if edit is None else lambda f: edit(t, keys, f)
                step = decoder.score(self.language, value, keys, edit=adjust)
                choice, logp = step.best()
                if observe is not None:
                    observe(t, keys, step, choice, logp)
                picked = torch.where(ended, CLOSE, choice)
                if wire is not None:
                    restored = wire(t, picked.clone(), ended.clone())
                    if restored.dtype != picked.dtype or not torch.equal(restored, picked):
                        raise ValueError("altered action in communication channel")
                    picked = restored
                answers.append(torch.stack((picked, torch.isfinite(logp).long()), dim=1))
                ended = ended | (picked == STOPS[0]) | (picked == STOPS[1])
                if t + 1 == limit or (len(ids) == 1 or t % 4 == 3) and bool(ended.all()):
                    break
                value = decoder.states(
                    self.language,
                    picked[:, None],
                    local,
                    cache=cache,
                    steps=length + t,
                    visible=visibility[..., : ids.size(1) + t + 1],
                    images=images,
                )[:, 0]
        output = []
        for row in torch.stack(answers, dim=1).tolist():
            seq = []
            for word, ok in row:
                if not ok:
                    raise ArithmeticError("nonfinite decision")
                seq.append(word)
                if word in STOPS:
                    break
            output.append(tuple(seq))
        return output
