"""Read a document and a conversation with one visual backbone.

A single physical action expresses lack of an answer. Its probability is
the sum of a unit null route and a strip learned from the CoQA training
data. Only a page quotation returns source coordinates. No text lookup
or prompt chooses the output alphabet or the response path.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load

from . import turn_reader as t

UNKNOWN = 2
DEFAULT = t.DEFAULT.parent / "shared-turns"
MANIFEST = "reader.json"
FORMAT = "EquiSymbol/SharedTurns/1"


def log_target(normalizer, words, spans, symbol, *, shared):
    """symbol = -2 for no span, -1 for quote only, else a learned bank row.

    For any non-rejection with both an address and a bank spelling we keep
    the union of the original routes as in the previous experiment.
    """
    tagged_unknown = symbol == UNKNOWN
    none = symbol == -2
    reject = tagged_unknown | none
    log_mass = words.gather(1, symbol.clamp_min(0)[:, None]).squeeze(1)
    ordinary = torch.logaddexp(log_mass.masked_fill(symbol < 0, t.law.MASK), spans)
    word = words[:, UNKNOWN]
    negative = (
        torch.logaddexp(word, torch.zeros_like(word))
        if shared
        else word.masked_fill(none, 0.0)
    )
    return F.softplus(normalizer, threshold=50), torch.where(reject, negative, ordinary)


def objective(v, y, labels, *, order=None, shared):
    prior, members, sites, lang = y
    a, b, symbol, weight = labels.unbind(1)
    norm, words, spans = t.law.marginal(
        v, prior, members, torch.zeros_like(v.location), sites
    )
    logz, reward = log_target(norm, words, spans, symbol, shared=shared)
    loss = (logz - reward).masked_fill(weight == 0, 0) * weight.float() * 0.5
    if order is not None:
        _, att = t.law.assemble(v, order)
        j = order.page[None, :]
        good = att.masked_fill(
            ~((j >= a[:, None]) & (j < b[:, None])), t.law.MASK
        ).logsumexp(1)
        rationale = (att.logsumexp(1) - good).masked_fill(a < 0, 0.0)
    else:
        rationale = torch.zeros_like(loss)
    ll = F.cross_entropy(v.language[members[:, 0]], lang, reduction="none")
    return torch.stack((loss, rationale, ll), 1)


def unify(header):
    """Distribute the unit route across overlapping views by owned width.

    Each call covers a positive share of starts. Since those shares sum to
    one, the pooled refusal score is 1 + sum(width * exp(logit)) exactly in
    real arithmetic. The transformed logits do not touch any quote.
    """
    if header.shape != (t.EXTRAS,) or not np.isfinite(header).all():
        raise ValueError("Invalid local action scores")
    row = header.astype(np.float64, copy=True)
    row[1 + UNKNOWN] = np.logaddexp(0.0, row[1 + UNKNOWN])
    return row


class SharedRun(t.Run):
    def read(self, part, *args):
        header, body = super().read(part, *args)
        return unify(header), body


@dataclass(frozen=True)
class Release:
    arm: str
    state: str
    bank: tuple[str, ...]
    joint: str
    camera: str

    def __post_init__(self):
        if (
            self.arm not in ("tagged", "shared")
            or len(self.bank) != t.law.WORDS
            or len(set(self.bank)) != len(self.bank)
        ):
            raise ValueError("Incomplete reader")
        for h in (self.state, self.joint, self.camera, *self.bank):
            if (
                not isinstance(h, str)
                or len(h) != 64
                or any(c not in "0123456789abcdef" for c in h)
            ):
                raise ValueError("Invalid file identity")


class Reader(t.Reader):
    @classmethod
    def load(cls, *, sha256, root=DEFAULT, device="cpu", graphs=False):
        item = json.loads(t.checked(Path(root) / MANIFEST, sha256))
        if item["format"] != FORMAT:
            raise ValueError("Unexpected reader release")
        return cls.restore(
            Release(**item["reader"]), root=root, device=device, graphs=graphs
        )

    @classmethod
    @torch.inference_mode()
    def restore(cls, release, *, root=DEFAULT, device="cpu", graphs=False):
        if not isinstance(release, Release):
            raise ValueError("Expected a complete weight manifest")
        parent = t.Reader.restore(
            device=device,
            graphs=False,
            root=root,
            arm="joint",
            state=None,
            camera=release.camera,
            joint=release.joint,
            bank=(),
        )
        field = parent.system
        net = t.law.Network(field.reader)
        path = Path(root) / (release.arm + ".safetensors")
        net.load_state_dict(load(t.checked(path, release.state)), strict=True)
        net.requires_grad_(False).eval().to(field.device)
        if not all(torch.isfinite(v).all() for v in net.parameters()):
            raise ValueError("Invalid reader parameters")
        field.attention = SharedRun(net, field.attention.lexicon, graphs)
        words = []
        # Reuse the original packets without opening any training corpus.
        for i, pin in enumerate(release.bank):
            raw = t.checked(t.DEFAULT / "course" / f"bank-{i:02d}.eqg", pin)
            ans = t.Carrier.receive(t.lexicon(), raw)
            if ans.corrections or not 1 <= len(ans.ink) <= t.BAND:
                raise ValueError("Damaged answer strip")
            words.append(ans.ink)
        out = cls(field, "words", words)
        out.release = release
        return out

    @staticmethod
    def declined(step):
        return step.output.word == UNKNOWN

    def rejection_digest(self):
        return self.release.bank[UNKNOWN]
