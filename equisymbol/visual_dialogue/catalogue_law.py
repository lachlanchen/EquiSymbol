"""Branch and bound for a finite set of printable names, allowing all segmentations.

A node is an autoregressive history, never a hidden state merged by visible
string equality. The trie is used only to calculate per-name upper bounds.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
from typing import Callable

import numpy as np

SCALE = 1 << 44


def weights(logits, n, stops):
    """An exact positive integral law on all content and stop events."""
    v = np.asarray(logits, dtype=np.float64)
    m = max(stops)
    if not n <= min(stops) or v.ndim != 1 or len(v) <= m or n + len(stops) > 262143:
        raise ValueError("Wrong vocabulary")
    legal = np.concatenate([v[:n], v[list(stops)]])
    if not np.isfinite(legal).all():
        raise ArithmeticError("Non-finite score")
    with np.errstate(under="ignore"):
        mass = np.floor(SCALE * np.exp(legal - np.max(legal))).astype(np.int64) + 1
    # The last entry is a permanent zero for the padding slot in Branch.
    result = np.zeros(m + 2, dtype=np.int64)
    result[:n] = mass[:n]
    result[list(stops)] = mass[n:]
    return result, int(mass.sum())


@dataclass(frozen=True)
class Branch:
    # These positions agree with all title strings that start at this node.
    names: np.ndarray
    # Allowed next actions by compatible name. A row may allow several actions.
    actions: np.ndarray
    children: np.ndarray
    leaf: int | None


def compile_branch(rows, leaf):
    indices = np.array(sorted(rows), dtype=np.int64)
    width = max(map(len, rows.values()))
    actions = np.full((len(indices), width), -1, dtype=np.int64)
    for i, key in enumerate(indices):
        group = rows[key]
        actions[i, : len(group)] = group
    labels = set(chain.from_iterable(v for k, v in rows.items() if k != leaf))
    return Branch(indices, actions, np.array(sorted(labels), dtype=np.int64), leaf)


@dataclass(frozen=True)
class Decision:
    name: str | None
    witness: tuple[int, ...] | None
    certified: bool
    stable: bool
    coarse: bool
    lower: int
    rival: int
    remaining: int
    denominator: int
    visited: tuple[tuple[int, ...], ...]

    def record(self):
        # Use decimal strings for the exact, potentially very wide integers.
        return dict(
            name=self.name,
            witness=self.witness,
            certified=self.certified,
            stable=self.stable,
            coarse=self.coarse,
            lower=str(self.lower),
            rival=str(self.rival),
            remaining=str(self.remaining),
            denominator=str(self.denominator),
            visited=self.visited,
        )


class Inventory:
    def __init__(self, names, pieces, stops):
        self.names = tuple(sorted(set(names), key=lambda x: x.encode("utf8")))
        self.pieces = tuple(pieces)
        self.stops = tuple(stops)
        self.horizon = 1 + max((len(x.encode()) for x in self.names), default=0)
        if (
            not self.names
            or any(not t for t in self.names)
            or self.horizon > 65
            or not self.stops
            or len(set(self.stops)) != len(self.stops)
            or min(self.stops) < len(self.pieces)
        ):
            raise ValueError("Empty or incompatible catalogue")
        code = {piece: i for i, piece in enumerate(self.pieces)}
        if len(code) != len(self.pieces) or b"" in code:
            raise ValueError("Every content action must have distinct, nonempty bytes")
        items = defaultdict(dict)
        leaf = {}
        counts = []
        for i, name in enumerate(self.names):
            value = name.encode("utf8")
            if any(value[j : j + 1] not in code for j in range(len(value))):
                raise ValueError("Catalogue lacks a byte action")
            leaf[value] = i
            items[value][i] = self.stops
            paths = [1] + [0] * len(value)
            for j in range(len(value)):
                allowed = []
                for end in range(j + 1, len(value) + 1):
                    token = code.get(value[j:end])
                    if token is not None:
                        allowed.append(token)
                        paths[end] += paths[j]
                items[value[:j]][i] = allowed
            counts.append(paths[-1])
        self.paths = tuple(counts)
        self.nodes = {
            key: compile_branch(rows, leaf.get(key)) for key, rows in items.items()
        }

    def decide(
        self, read: Callable[[tuple[int, ...]], np.ndarray], *, budget: int = 16
    ):
        """Read the root and at most budget feedback histories.

        Only the next budget visits need ordering. Every child, even a pruned
        one, pays into each reachable rival's upper probability and the residual.
        """
        if (
            isinstance(budget, bool)
            or not isinstance(budget, int)
            or not 0 <= budget <= 128
        ):
            raise ValueError("Invalid search allowance")
        n = len(self.pieces)
        upper = np.ones(len(self.names), dtype=object)
        lower = {}
        stories = {}
        denominator = remaining = 1
        queue = [(1, (), b"")]
        visited = []
        winner = witness = None
        best = 0
        other = 1
        enough = coarse = stable = False
        for step in range(budget + 1):
            numerator, history, prefix = queue.pop(0)
            branch = self.nodes[prefix]
            children = branch.children
            v, total = weights(read(history), n, self.stops)
            visited.append(history)
            allowed = v[branch.actions].sum(axis=1)
            keep = v[children]
            denominator *= total
            upper *= total
            upper[branch.names] -= numerator * (total - allowed).astype(object)
            unexpanded = numerator * int(keep.sum())
            remaining = (remaining - numerator) * total + unexpanded
            lower = {k: x * total for k, x in lower.items()}
            stories = {k: (p * total, h) for k, (p, h) in stories.items()}
            y = branch.leaf
            if y is not None:
                lower[y] = lower.get(y, 0) + numerator * sum(
                    int(v[j]) for j in self.stops
                )
                for j in self.stops:
                    candidate = numerator * int(v[j])
                    path = history + (j,)
                    if (
                        y not in stories
                        or candidate > stories[y][0]
                        or (candidate == stories[y][0] and path < stories[y][1])
                    ):
                        stories[y] = (candidate, path)
            if lower:
                winner = min(lower, key=lambda k: (-lower[k], k))
                best = lower[winner]
                witness = stories[winner][1]
                other = max(
                    upper[:winner].max(initial=0), upper[winner + 1 :].max(initial=0)
                )
                rival = max((x for k, x in lower.items() if k != winner), default=0)
                coarse = best > rival + remaining
                enough = best > other
                stable = (best - other) * SCALE > 2 * self.horizon * (
                    n + len(self.stops)
                ) * denominator
                if not (
                    rival <= other <= rival + remaining
                    and best <= upper[winner] <= denominator
                ):
                    raise ArithmeticError("Broken allocation")
            else:
                other = upper.max(initial=0)
            if not 0 <= remaining + sum(lower.values()) <= denominator:
                raise ArithmeticError("Invalid completion or residual mass")
            if enough or step == budget or remaining == 0:
                break
            room = budget - step
            # Children are in address order. Stable sorting preserves that tie.
            next_rows = [(x * total, h, b) for x, h, b in queue]
            for j in np.argsort(-keep, kind="stable")[:room]:
                token = int(children[j])
                next_rows.append(
                    (
                        numerator * int(keep[j]),
                        history + (token,),
                        prefix + self.pieces[token],
                    )
                )
            queue = sorted(next_rows, key=lambda q: (-q[0], q[1]))[:room]
            if not queue:
                raise ArithmeticError("Unresolved frontier lost")
        return Decision(
            None if winner is None else self.names[winner],
            witness,
            enough,
            stable,
            coarse,
            best,
            int(other),
            remaining,
            denominator,
            tuple(visited),
        )
