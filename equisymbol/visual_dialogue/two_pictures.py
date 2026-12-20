"""A small continuation confined to two inline pictures in a fresh conversation."""

from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from safetensors.torch import load
import torch

from . import network, page_path, prompt, session


@dataclass(frozen=True)
class Memory(session.Past):
    # Cached keys have to be used with the same weights that produced them.
    paired: bool


def choose(target, history):
    if history is not None:
        if not isinstance(history, Memory):
            raise ValueError("Hidden states come from a different reader")
        return history.paired
    return len(target.planes) == 2


class First:
    paired = False

    def _generate(self, target, past, limit, callback, intervene, inspect):
        args = target, past, limit, callback, intervene, inspect
        if self.source is not None:
            self.paired = False
            return super()._generate(*args)
        previous = past
        if previous is None and not self.reuse and self.history is not None:
            saved = self.history
            if target.ids[: saved.n + 1] == saved.content.ids + (prompt.END,):
                previous = saved
        use = choose(target, previous)
        with self.model.two.apply_to(self.model.trunk) if use else nullcontext():
            answer, ready = super()._generate(*args)
        if ready is not None:
            ready = Memory(ready.content, ready.keys, use)
        self.paired = use
        return answer, ready


class Direct(First, session.Session):
    pass


class WithPage(First, page_path.Session):
    pass


class Model(session.Model):
    def __init__(self, owner, update, *, label, pin):
        if (
            owner.delta is not None
            or owner.about.get("edition") not in ("public", "page")
            or update.training
            or any(p.requires_grad for p in update.parameters())
        ):
            raise ValueError("Select one public trunk and one frozen picture update")
        super().__init__(owner.proc, owner.trunk, owner.detector, name="two")
        self.lock = owner.lock
        self.two = update
        self.kind = Direct
        if owner.about["edition"] == "page":
            self.kind = WithPage
            self.update = owner.update
        n = sum(p.numel() for p in update.parameters())
        self.about = dict(
            owner.about,
            model=self.name,
            edition="two",
            inline_label=label,
            inline_sha256=pin,
            parameters=owner.about["parameters"] + n,
            components={**owner.about["components"], "two_pictures": n},
        )

    def stream(self, page=None, *, reuse=True):
        return self.kind(self, page, reuse=reuse)


def attach(owner, path, *, label, expected):
    raw = Path(path).read_bytes()
    if (
        label not in ("answer", "match")
        or len(raw) > 8 << 20
        or sha256(raw).hexdigest() != expected
    ):
        raise ValueError("Wrong picture reader")
    options = load(raw)
    if any(
        v.dtype != torch.float32 or not torch.isfinite(v).all()
        for v in options.values()
    ):
        raise ValueError("Invalid low-rank weights")
    delta = network.Update(owner.trunk, rank=8)
    delta.load_state_dict(options, strict=True)
    delta.eval().requires_grad_(False).to(owner.trunk.device)
    return Model(owner, delta, label=label, pin=expected)
