"""Verify both cohorts, all logit vectors and every physical reply, without keys.

A second search accounts for every live history. It propagates a *fixed* common
denominator down a heap, then contributes whole unresolved histories to adjacent
ranges of UTF-8 strings. No recursive upper-bound update is used here.
"""

from bisect import bisect_left
from collections import defaultdict
from heapq import heappop, heappush
from math import prod
import sys
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
import torch
from equisymbol.visual_dialogue import pictured_catalogue as m, chronology, volume, ink
from . import study as s, emit
from .study import c


def same(observed, stored):
    if c.orjson.loads(c.orjson.dumps(observed)) != c.orjson.loads(
        c.orjson.dumps(stored)
    ):
        raise AssertionError("Archive disagreement")


class HeapReader:
    def __init__(self, inventory):
        self.index = inventory
        dictionary = {p: i for i, p in enumerate(inventory.pieces)}
        self.names = names = [name.encode() for name in inventory.names]
        self.leaves = {b: i for i, b in enumerate(names)}
        self.arcs = arcs = defaultdict(set)
        self.bounds = {}
        for target in names:
            # A multi-byte append can end at any reachable byte boundary.
            for j in range(len(target)):
                for end in range(j + 1, len(target) + 1):
                    code = dictionary.get(target[j:end])
                    if code is not None:
                        arcs[target[:j]].add(code)
                z = target[: j + 1]
                self.bounds[z] = bisect_left(names, z), bisect_left(names, z + b"\xff")
        self.n = len(inventory.pieces)
        self.stops = inventory.stops

    def values(self, raw):
        legit = np.empty(self.n + len(self.stops), dtype=np.float64)
        legit[: self.n] = raw[: self.n]
        legit[self.n :] = raw[list(self.stops)]
        assert np.isfinite(legit).all()
        with np.errstate(under="ignore"):
            w = np.ldexp(np.exp(legit - legit.max()), 44).astype(np.int64) + 1
        return w, int(w.sum())

    def verify(self, record, rows):
        visited = [tuple(h) for h in record["visited"]]
        if not 1 <= len(visited) <= m.MAX_CALLS + 1:
            raise ValueError("Number of calls")
        laws = [self.values(rows[h]) for h in visited]
        total = prod(t for _, t in laws)
        queue = [(-total, (), b"")]
        complete = defaultdict(int)
        witnesses = defaultdict(list)
        for requested, (weights, den) in zip(visited, laws, strict=True):
            neg, h, prefix = heappop(queue)
            if h != requested or neg % den:
                raise ValueError("Uncertified expansion order")
            unit = -neg // den
            if prefix in self.leaves:
                k = self.leaves[prefix]
                for i, stop in enumerate(self.stops):
                    value = unit * int(weights[self.n + i])
                    complete[k] += value
                    witnesses[k].append((-value, h + (stop,)))
            for token in self.arcs[prefix]:
                piece = self.index.pieces[token]
                heappush(
                    queue, (-unit * int(weights[token]), h + (token,), prefix + piece)
                )
        # Range sums. All names in one prefix interval receive the same slack.
        delta = [0] * (len(self.names) + 1)
        residual = 0
        for neg, _, prefix in queue:
            lo, hi = self.bounds[prefix]
            delta[lo] -= neg
            delta[hi] += neg
            residual -= neg
        k = min(complete, key=lambda i: (-complete[i], i), default=None)
        low = 0 if k is None else complete[k]
        best_alt = max((p for a, p in complete.items() if a != k), default=0)
        other = 0
        slack = 0
        for j, d in enumerate(delta[:-1]):
            slack += d
            assert slack >= 0
            if j != k:
                other = max(other, slack + complete.get(j, 0))
        assert slack + delta[-1] == 0 and residual + sum(complete.values()) <= total
        answer = dict(
            name=self.index.names[k] if k is not None else None,
            lower=str(low),
            denominator=str(total),
            rival=str(other),
            remaining=str(residual),
            certified=low > other,
            coarse=low > best_alt + residual,
            stable=(low - other) * 2**44
            > 2 * self.index.horizon * (self.n + len(self.stops)) * total,
            witness=None if k is None else min(witnesses[k])[1],
            visited=visited,
        )
        same(answer, record)
        return len(queue)


def archive_paths(run):
    if set(run["files"]) != set(emit.FILES):
        raise ValueError("Missing endpoint")
    return [c.check(s.OUTPUT / f, run["files"][f]) for f in emit.FILES]


class VerifyInk:
    def __init__(self, archive):
        self.archive = archive
        self.seen = set()

    def put(self, raw):
        pin = c.digest(raw)
        if pin not in self.seen:
            if self.archive.read(pin + ".eqg") != raw:
                raise ValueError("Wrong pixels")
            self.seen.add(pin)
        return pin

    def verify(self, n):
        if len(self.seen) != len(self.archive.namelist()) or n != len(self.seen):
            raise ArithmeticError("Unaccounted marks")


def check_row(cat, heap, codes, case, raw, reply, fd, confirm):
    if (
        not all(reply[k] == v for k, v in case.items())
        or c.digest(raw) != case["png"]
        or ink.visual_hash(ink.photo(raw)) != case["rgb"]
    ):
        raise ValueError("Projected question changed")
    calls = dict(name={}, order={})
    for call in reply["calls"]:
        k = tuple(call["history"])
        target = calls[call["kind"]]
        assert k not in target
        target[k] = emit.unpack(fd, call)
    names = calls["name"]
    order = calls["order"]
    assert list(order) == [(i,) for i in range(4)] and all(
        np.isfinite(x).all() for x in order.values()
    )
    expected = set()

    def read(history):
        expected.add(history)
        return names[history]

    choice = cat.inventory.decide(read, budget=m.MAX_CALLS)
    greedy = m.greedy(read)
    assert (
        expected == names.keys()
        and len(choice.visited) == reply["clocks"]["title_calls"]
    )
    assert len(expected) == reply["clocks"]["distinct_title_calls"]
    count = heap.verify(reply["titles"]["pooled"]["decision"], names)
    direction = m.decision(list(order.values()), codes)
    differential = [
        float(v[codes[i % 2]]) - float(v[codes[1 - i % 2]])
        for i, v in enumerate(order.values())
    ]
    assert sum(differential) == 4 * direction["mean"] and direction["reverse"] == (
        sum(differential) < 0
    )
    same(direction, reply["direction"])
    view = m.Readout(choice, m.visual_title(choice), direction, {}, greedy)
    titles = emit.titlepair(view, confirm)
    same(titles, reply["titles"])
    routes, pages, _ = emit.write_answers(cat, view, titles, confirm)
    same(routes, reply["arms"])
    same(pages, reply["pages"])
    return count, len(names), sum(len(a["outputs"]) for a in routes.values())


@torch.inference_mode()
def main(pin):
    t = s.begin("verified")
    torch.set_num_threads(1)
    data = s.read("answers", pin)
    meta = s.read("sources", data["bindings"][str(s.path("sources"))])
    cases, photos = s.inputs(meta)
    archive, arrays, packets = archive_paths(data)
    count = names = drawings = 0
    codes = data["read"]["labels"]
    assert (
        codes == [32, 33]
        and data["read"]["instructions"] == list(m.instructions())
        and data["read"]["name_prompt"] == m.ASK
    )
    records = c.consume(archive, data["files"][emit.FILES[0]])
    with volume.library() as book, arrays.open("rb") as fd, ZipFile(
        photos
    ) as images, ZipFile(packets) as marks:
        titles = m.titles(book)
        assert c.digest(c.orjson.dumps(titles)) == meta["inventory"]["digest"]
        cat = SimpleNamespace(
            inventory=m.index(titles),
            allowed=frozenset(titles),
            book=book,
            caption=chronology.restore(),
        )
        heap = HeapReader(cat.inventory)
        check = VerifyInk(marks)
        for i, (case, row) in enumerate(zip(cases, records, strict=True), 1):
            a, b, d = check_row(
                cat,
                heap,
                codes,
                case,
                images.read(case["png"] + ".png"),
                row,
                fd,
                check.put,
            )
            count += a
            names += b
            drawings += d
            if i % 64 == 0:
                print("checked", i, round(c.cost(t)["wall_s"], 2), flush=True)
        assert fd.read(1) == b"" and len(cases) == data["total"]
        check.verify(data["generation"]["unique_ink"])
    s.publish(
        "verified",
        t,
        c.pins(
            [
                s.A / "protocol.md",
                s.R / "audit.py",
                s.path("answers"),
                s.path("sources"),
            ]
        ),
        total=len(cases),
        distinct_name_calls=names,
        orders=4 * len(cases),
        live_histories=count,
        returned_packets=drawings,
        exact_equal=True,
        signals=data["files"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
