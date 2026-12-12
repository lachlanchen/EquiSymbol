"""Combine multiple observations of the same *visible* sign.

Evidence is deduplicated after the model's alphabet projection. Suggestions
are optional. The image never acquires a text label as a result of inference.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .stream_factor_code import Factors
from .stream_folio import Folio

R = 6
PAD, REPEAT, OTHER = 0, 1, 2
START = 3
D = 96
WINDOW = 2 * R
WIDTHS = (1, 2, 3, 4, 6)


class LocalLaw(nn.Module):
    """The centre is never supplied. A single table embeds and spells."""

    def __init__(self, alphabet, classes):
        super().__init__()
        self.table = nn.Embedding(alphabet, D)
        nn.init.normal_(self.table.weight, 0, 0.075)
        self.in_norm = nn.LayerNorm(D)
        self.project = nn.Linear(WINDOW * D, 256)
        self.out = nn.Linear(256, D)
        self.skip = nn.Linear(2 * D, D)
        self.norm = nn.LayerNorm(D)
        self.classes = classes
        self.offset = nn.Parameter(torch.zeros(classes))

    def forward(self, x, logprior):
        emb = self.in_norm(self.table(x))
        short = self.skip(emb[:, R - 1 : R + 1].flatten(1))
        local = self.out(F.dropout(F.gelu(self.project(emb.flatten(1))), 0.16, self.training))
        query = self.norm(short + local)
        return F.linear(query, self.table.weight[START : START + self.classes], self.offset + logprior)


def patterns(c, w):
    return (c[R - w : R], c[R : R + w], c[R - w : R + w])


class Backoff:
    """Successive Bayesian smoothing with pooled left, right and joint substrings."""

    def __init__(self, windows):
        self.groups = {}
        for w in WIDTHS:
            tab = [defaultdict(Counter) for _ in range(3)]
            for line in windows:
                c = tuple(map(int, line[:-1]))
                y = int(line[-1])
                for t, k in zip(tab, patterns(c, w), strict=True):
                    if any(k):
                        t[k][y] += 1
            self.groups[w] = tuple(dict(t) for t in tab)

    def prob(self, context, prior):
        c = tuple(map(int, context))
        p = prior.copy()
        for w, tables in self.groups.items():
            # Collect capped evidence from each pattern. A joint match
            # contributes twice the weight of a one-sided match.
            evidence = 0.0
            for t, k, weight in zip(tables, patterns(c, w), (1.0, 1.0, 2.0), strict=True):
                matches = t.get(k)
                if not matches:
                    continue
                count = sum(matches.values())
                rate = weight / (count + 2.0)
                evidence += count * rate
                for target, n in matches.items():
                    p[target] += n * rate
            p /= 1.0 + evidence
        return p


def neighbors(tokens, i):
    if i < 0 or i >= len(tokens):
        raise IndexError("Missing centre site")
    return tuple(tokens[t] if 0 <= t < len(tokens) else PAD for t in range(i - R, i + R + 1) if t != i)


def combine(logprob, logprior, correct=True):
    if (
        logprob.ndim != 2
        or logprob.shape[0] == 0
        or logprob.shape[1:] != logprior.shape
        or not np.isfinite(logprob).all()
        or not np.isfinite(logprior).all()
    ):
        raise ValueError("Positive distributions required")
    value = logprob.sum(axis=0, dtype=np.float64)
    if correct and len(logprob) > 1:
        value -= (len(logprob) - 1) * logprior
    return value


def ordered_unique(contexts):
    order = list(dict.fromkeys(tuple(map(int, x)) for x in contexts))
    if not order or any(len(x) != WINDOW for x in order):
        raise ValueError("Need at least one complete window")
    return order


def ranked(vec, k):
    if k < 1 or k > len(vec) or not np.isfinite(vec).all():
        raise ValueError("invalid rank")
    return np.argsort(-vec, kind="stable")[:k].tolist()


@dataclass(frozen=True)
class Evidence:
    line: int
    slot: int
    window: tuple[int, ...]


@dataclass(frozen=True)
class Annotation:
    evidence: tuple[Evidence, ...]
    unique: int
    ranked: tuple[str, ...]
    scores: tuple[float, ...]
    projection: Folio
    paths: bytes


class RecurrentSign:
    def __init__(self, alphabet, prior, network, windows, weight):
        self.alphabet = tuple(alphabet)
        self.labels = self.alphabet[: len(prior)]
        if (
            len(set(alphabet)) != len(alphabet)
            or not all(len(c) == 1 for c in alphabet)
            or not (0 < len(prior) <= len(alphabet))
            or list(self.labels) != sorted(self.labels)
            or not np.isfinite(prior).all()
            or np.min(prior) <= 0
            or abs(prior.sum() - 1) > 1e-10
            or not (0 <= weight <= 1)
        ):
            raise ValueError("Malformed distribution")
        self.lex = {c: i + START for i, c in enumerate(alphabet)}
        self.prior = prior
        self.logprior = np.log(prior)
        self.weight = weight
        self.net = network.eval()
        self.backoff = Backoff(windows)
        self.code = Factors(len(self.labels))

    @classmethod
    def load(cls, path, expected):
        """The local release has only data files and a small rule manifest."""
        from safetensors.torch import load as weights

        path = Path(path)
        raw = (path / "model.json").read_bytes()
        if not expected or sha256(raw).hexdigest() != expected:
            raise ValueError("unknown reading law")
        h = json.loads(raw)

        def checked(name):
            b = (path / name).read_bytes()
            if sha256(b).hexdigest() != h["files"][name]:
                raise ValueError("damaged state")
            return b

        from io import BytesIO

        with np.load(BytesIO(checked("counts.npz")), allow_pickle=False) as m:
            alphabet = "".join(map(chr, m["chars"].tolist()))
            prior = m["prior"]
            data = m["windows"]
        net = LocalLaw(len(alphabet) + START, len(prior))
        net.load_state_dict(weights(checked("reader.safetensors")), strict=True)
        return cls(alphabet, prior, net, data, h["neural"])

    def observe(self, joint, documents, glyph):
        """First exact physical occurrence on each line. Ignore all side labels."""
        if joint.known(glyph) is not None:
            raise ValueError("Select an anonymous bitmap")
        needle = glyph.anonymous()
        found = []
        for line, doc in enumerate(documents):
            frame = doc.strip_labels()
            if needle not in frame.cells:
                continue
            at = frame.cells.index(needle)
            tokens = [
                REPEAT if c == needle else self.lex.get(joint.known(c), OTHER) for c in frame.cells
            ]
            found.append(Evidence(line, at, neighbors(tokens, at)))
        if not found:
            raise ValueError("Requested shape absent")
        return tuple(found)

    @torch.inference_mode()
    def distributions(self, contexts):
        rows = np.asarray(contexts, dtype=np.int64)
        if (
            rows.ndim != 2
            or rows.shape[1] != WINDOW
            or not (1 <= len(rows) <= 256)
            or rows.min() < 0
            or rows.max() >= len(self.alphabet) + START
        ):
            raise ValueError("Bad frame")
        table = np.stack([self.backoff.prob(x, self.prior) for x in contexts])
        logits = self.net(torch.from_numpy(rows), torch.tensor(self.logprior, dtype=torch.float32))
        neural = F.softmax(logits.double(), dim=-1).numpy()
        return table, neural, table * (1 - self.weight) + neural * self.weight

    def logs(self, contexts):
        return tuple(np.log(x) for x in self.distributions(contexts))

    def decode(self, ids):
        payload = self.code.pack(ids)
        got = self.code.recover(payload)
        return tuple(self.labels[x] for x in got.ids), payload

    def suggest(self, joint, documents, glyph, k=5):
        evidence = self.observe(joint, documents, glyph)
        # Canonical sorting also fixes summation order for an unlabelled set.
        unique = sorted(ordered_unique(x.window for x in evidence))
        if len(unique) > 1024:
            raise ValueError("Split long context sets")
        logs = np.concatenate([self.logs(unique[i : i + 128])[-1] for i in range(0, len(unique), 128)])
        scores = combine(logs, self.logprior)
        ids = ranked(scores, min(k, len(self.labels)))
        names, paths = self.decode(ids)
        printed = joint.alphabet.spelling.render("".join(names).encode())
        proj = joint.read(joint.encode(printed.strip_labels())).cells
        if "".join(joint.known(c) for c in proj.cells) != "".join(names):
            raise ValueError("changed projection")
        return Annotation(
            evidence,
            len(unique),
            names,
            tuple(float(scores[i] - scores[ids[0]]) for i in ids),
            proj,
            paths,
        )

    @staticmethod
    def preview(doc, glyph, result):
        """Preserve the source. Preview is an additive, removable annotation."""
        return Folio(
            tuple(
                replace(x, suggested=result.ranked[0], method="context-suggestion")
                if x.anonymous() == glyph.anonymous()
                else x
                for x in doc.cells
            )
        )
