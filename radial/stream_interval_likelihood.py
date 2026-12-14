"""Choose physical glyphs using the probability of a complete reading.

Every address retains its visual score. The language evidence is bounded by
five bits even when a proposed answer is outside the text model's window.
The probability of an answer is conditional on the estimated question and
article. It is never used as the probability of a glyph or a pixel.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import log, exp, log1p, fsum, isfinite
from typing import NamedTuple
import numpy as np
import torch
from torch.nn import functional as F

from .stream_selection_input import INTERVAL, CELLS
from .stream_pointer_attention import frame
from .stream_codec import END
from .stream_partner import STOPS, LIMIT

BAND = log(32.0)
ROUNDING = 1.0e-8


@dataclass(frozen=True)
class Plan:
    ids: tuple[int, ...]
    paths: tuple[tuple[int, ...], ...]
    # (flat visual address, language path index, visual logit)
    candidates: tuple[tuple[int, int, float], ...]
    upper: float | None
    legal: int
    best: int
    maximum: float
    capacity: int

    def fits(self, path):
        return len(self.ids) + len(path) <= self.capacity


def shortlist(a, length):
    """Retain all locations that can possibly tie for first place."""
    scores = np.asarray(a, dtype=np.float64)
    if scores.shape != (length * INTERVAL,) or not 1 <= length < CELLS:
        raise ValueError("One score per starting position and permitted width")
    valid = (np.arange(length)[:, None] + np.arange(INTERVAL)[None, :] < length).reshape(-1)
    if not (np.isfinite(scores[valid]).all() and np.isneginf(scores[~valid]).all()):
        raise ValueError("Require finite logits on legal intervals and -inf elsewhere")
    best = int(scores.argmax())
    top = float(scores[best])
    keep = scores >= top - BAND - ROUNDING
    skipped = valid & ~keep
    upper = float(scores[skipped].max()) + BAND if skipped.any() else None
    if upper is not None and not upper < top:
        raise ArithmeticError("Insufficient precision for pruning")
    return scores, np.flatnonzero(keep), upper, int(valid.sum()), best, top


def prepare(method, alphabet, question, article, logits):
    if (
        method not in ("native", "partner")
        or not question
        or not article
        or len(question) + len(article) > CELLS
    ):
        raise ValueError("Invalid language evidence or reading")
    ids, _ = frame(method, alphabet, question, article)
    limit = 1024 if method == "native" else LIMIT
    s, idx, upper, legal, best, top = shortlist(logits, len(article))
    keep = []
    seen = {}
    for slot in idx.tolist():
        i, j = divmod(slot, INTERVAL)
        action = tuple(alphabet.encode(article[i : i + j + 1]))
        if not action or any(not alphabet.words[x] for x in action):
            raise ValueError("Answer contains a control or no visible content")
        keep.append((slot, seen.setdefault(action, len(seen)), float(s[slot])))
    return Plan(ids, tuple(seen), tuple(keep), upper, legal, best, top, limit)


class Row(NamedTuple):
    prompt: int
    path: int  # -1 for initial predictions
    inputs: tuple[int, ...]
    at: int


def group(rows, budget):
    if budget <= 0:
        raise ValueError("Token budget must be positive")
    batch = []
    for item in sorted(rows, key=lambda v: len(v.inputs)):
        if batch and (len(batch) + 1) * len(item.inputs) > budget:
            yield batch
            batch = []
        batch.append(item)
    if batch:
        yield batch


class Likelihood:
    """Use the frozen language model and its ordinary, tied output table."""

    def __init__(self, method, net, alphabet):
        if method not in ("native", "partner") or net.training:
            raise ValueError("Use an evaluation model")
        self.device = next(net.parameters()).device
        self.method, self.net, self.alphabet = method, net, alphabet
        if method == "native":
            self.stops = (END,)
            self.output = net.dic().detach()
            if net.cfg.context != 1024:
                raise ValueError("Incompatible context")
        else:
            self.output = net.get_input_embeddings().weight.detach()
            self.stops = STOPS
        if self.output.ndim != 2 or self.output.shape[0] <= max(self.stops):
            raise ValueError("Invalid output alphabet")

    def prepare(self, q, p, s):
        return prepare(self.method, self.alphabet, q, p, s)

    def hidden(self, x):
        if self.method == "native":
            return self.net.states(x, self.output)
        return self.net(input_ids=x, use_cache=False).last_hidden_state

    @torch.inference_mode()
    def evaluate(self, plans, budget=4096):
        """Right padding cannot change a prefix. Project only the scored states."""
        requests = []
        first = []
        rest = []
        for a, p in enumerate(plans):
            first.append([None] * len(p.paths))
            rest.append([None] * len(p.paths))
            valid = [j for j, v in enumerate(p.paths) if p.fits(v)]
            if not valid:
                continue
            requests.append(Row(a, -1, p.ids, len(p.ids) - 1))
            for j in valid:
                requests.append(Row(a, j, p.ids + p.paths[j], len(p.ids)))
        stats = dict(forwards=0, padded=0, tokens=0, output_states=0)
        for batch in group(requests, budget):
            t = len(batch[-1].inputs)
            packed = torch.tensor(
                [v.inputs + (0,) * (t - len(v.inputs)) for v in batch],
                device=self.device,
                dtype=torch.long,
            )
            states = self.hidden(packed)
            stats["forwards"] += 1
            stats["padded"] += packed.numel()
            stats["tokens"] += sum(len(v.inputs) for v in batch)
            # Different strings that begin with the same token share exactly one
            # initial probability, including under finite-precision evaluation.
            select = []
            src = []
            columns = []
            dest = []
            for i, v in enumerate(batch):
                p = plans[v.prompt]
                n = len(select)
                select.extend(range(i * t + v.at, i * t + len(v.inputs)))
                if v.path < 0:
                    for j, w in enumerate(p.paths):
                        if p.fits(w):
                            src.append(n)
                            columns.append(w[0])
                            dest.append((v.prompt, j, -1))
                else:
                    w = p.paths[v.path]
                    rest[v.prompt][v.path] = [None] * len(w)
                    for offset, task in enumerate(w[1:]):
                        src.append(n + offset)
                        columns.append(task)
                        dest.append((v.prompt, v.path, offset))
                    src.append(n + len(w) - 1)
                    columns.append(-1)
                    dest.append((v.prompt, v.path, len(w) - 1))
            stats["output_states"] += len(select)
            feat = states.flatten(0, 1).index_select(0, torch.tensor(select, device=self.device))
            del states
            rows = torch.tensor(src, device=self.device)
            cols = torch.tensor(columns, device=self.device)
            result = torch.full((len(dest),), float("nan"), dtype=torch.float32, device=self.device)
            for start in range(0, len(feat), 192):
                end = min(start + 192, len(feat))
                lp = F.linear(feat[start:end], self.output).float().log_softmax(-1)
                stop = lp[:, list(self.stops)].logsumexp(-1).clamp_max(0)
                # Gather without a host-to-device round trip per token.
                j = (rows - start).clamp(0, end - start - 1)
                values = torch.where(cols < 0, stop[j], lp[j, cols])
                result = torch.where((rows >= start) & (rows < end), values, result)
                del lp
            for (a, j, k), value in zip(dest, result.tolist(), strict=True):
                if k < 0:
                    first[a][j] = value
                else:
                    rest[a][j][k] = value
        paths = []
        for p, x, y in zip(plans, first, rest, strict=True):
            scored = []
            for w, z, b in zip(p.paths, x, y, strict=True):
                if not p.fits(w):
                    if z is not None or b is not None:
                        raise ValueError("Unexpected score outside context")
                    scored.append(None)
                else:
                    scored.append((z, *b))
            paths.append(tuple(scored))
        return paths, stats


def boosts(plan, likelihood):
    b = []
    for path, record in zip(plan.paths, likelihood, strict=True):
        if not plan.fits(path):
            if record is not None:
                raise ValueError("Unexpected evidence outside context")
            b.append((0.0, 0.0))
        else:
            if (
                record is None
                or len(record) != len(path) + 1
                or not all(isfinite(z) and z <= 0 for z in record)
            ):
                raise ValueError("Missing or invalid token or stop")
            b.append((log1p(31 * exp(record[0])), log1p(31 * exp(fsum(record)))))
    return b


def winner(plan, likelihood):
    """Return the original position, a first-token control and a complete score."""
    evidence = boosts(plan, likelihood)
    results = {}
    for z, arm in enumerate(("first", "stopped")):
        rank = sorted(
            ((s + evidence[j][z], i) for i, j, s in plan.candidates), key=lambda v: (-v[0], v[1])
        )
        score, addr = rank[0]
        if score < plan.maximum or (plan.upper is not None and score <= plan.upper):
            raise ArithmeticError("A competitor could have been missed")
        other = [v for v in (rank[1][0] if len(rank) > 1 else None, plan.upper) if v is not None]
        results[arm] = dict(
            address=addr,
            score=score,
            rival_upper=max(other, default=None),
            ties=sum(1 for x, _ in rank if x == score),
        )
    return results


def normalize(plan, paths, logits):
    """Evaluate a sparse law and bound the winner's probability for the full law.

    Entries outside the certified set get their original weight in the sparse
    law. Each full-law weight there is between one and 32 times that weight.
    Only winner identity, not the full normalizer, is exact after pruning.
    """
    winners = winner(plan, paths)
    evidence = boosts(plan, paths)
    a = np.asarray(logits, dtype=np.float64)
    for z, arm in enumerate(("first", "stopped")):
        sparse = a.copy()
        omitted = a.copy()
        for i, j, s in plan.candidates:
            if sparse[i] != s:
                raise ValueError("Wrong visual logits")
            sparse[i] += evidence[j][z]
            omitted[i] = -np.inf
        w = winners[arm]
        if int(sparse.argmax()) != w["address"] or float(sparse.max()) != w["score"]:
            raise ArithmeticError("Win was not preserved")
        mass = np.exp(sparse - w["score"])
        denom = float(mass.sum())
        tail = float(np.exp(omitted - w["score"]).sum())
        mass[w["address"]] = 0.0
        w.update(
            sparse=1.0 / denom, runner=float(mass.max()) / denom, full_lower=1.0 / (denom + 31 * tail)
        )
    return winners
