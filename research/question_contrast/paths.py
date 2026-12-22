"""Independently reconstruct the two sets of leaves as complete literal paths."""

from collections import Counter
from functools import lru_cache

from radial.stream_visible_law import Edge
from equisymbol.visual_dialogue import surface, question_contrast as contrast


def audit(lessons):
    index = surface.partner()
    alphabet = index.joint.alphabet
    branches = contrast.branches()
    book = index.book()

    @lru_cache(maxsize=None)
    def event(mark):
        if isinstance(mark, int):
            return mark
        cell = alphabet.spelling.cell(mark)
        result = book.event(Edge(cell=cell))
        assert book.edge(result).cell.rgba == cell.rgba
        return result

    def path(i):
        if i in surface.STOPS:
            return (2 + surface.STOPS.index(i),)
        return (*alphabet.words[i].decode("utf-8", "surrogateescape"), 0)

    wanted = {}
    pairs = {}
    flat = []
    for p in lessons:
        replies = tuple(tuple(v["target"]) for v in p["examples"])
        contrast.validate(replies)
        pair = branches.pair(replies)
        if pair is None:
            assert len(replies) == 1 or replies[0] == replies[1]
            continue
        t = next(i for i, (a, b) in enumerate(zip(*replies)) if a != b)
        heads = [path(answer[t]) for answer in replies]
        d = next(i for i, (a, b) in enumerate(zip(*heads)) if a != b)
        assert (t, d) == (pair.time, pair.depth)
        for head, observed in zip(heads, [pair.x, pair.y], strict=True):
            prefix = head[: d + 1]
            wanted.setdefault(prefix, set())
            if prefix in pairs:
                assert pairs[prefix] == observed
            pairs[prefix] = observed
            flat.append(len(observed))
    sizes = sorted({len(k) for k in wanted})
    for i in (*range(surface.CONTENT), *surface.STOPS):
        marks = path(i)
        # The alternative path below uses neither branch offsets nor
        # lexicographic ranges as its criterion for membership.
        encoded = b"".join(int(event(x)).to_bytes(2, "big") for x in marks)
        assert encoded == branches.by_id[i]
        for n in sizes:
            if n > len(marks):
                break
            group = marks[:n]
            if group in wanted:
                wanted[group].add(i)
    for k, v in wanted.items():
        assert v == set(pairs[k]) and len(v) == len(pairs[k])
    return dict(
        addresses=len(branches.by_id),
        visible_events=event.cache_info().currsize,
        checked_branches=len(pairs),
        checked_members=sum(map(len, wanted.values())),
        compared_pairs=len(flat) // 2,
        size_buckets=Counter(
            "one"
            if n == 1
            else "under_100"
            if n < 100
            else "under_1k"
            if n < 1000
            else "largest"
            for n in flat
        ),
        largest=max(flat, default=0),
        exact=True,
    )
