"""Independent edit, alignment, address and interval checks on the complete emission."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import sys
import time
import unicodedata

import numpy as np

from research import grade_stream_nom_reader as grade
from research import emit_stream_nom_reader as emit
from research import build_stream_nom_reader as fit
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

CHECK = fit.PUB / "recount.json"


def edits(left, right):
    """Levenshtein recurrence by row, independent of rapidfuzz."""
    a = list(range(len(left) + 1))
    for i, x in enumerate(right, 1):
        b = [i]
        for j, y in enumerate(left, 1):
            b.append(min(a[j] + 1, b[-1] + 1, a[j - 1] + (x != y)))
        a = b
    return a[-1]


def clean(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s) if not c.isspace())


def aligned(chars, boxes, pairs):
    """Compute a longest order-respecting match by rectangular dynamic programming."""
    b = np.array(boxes, dtype="i8").reshape(-1, 4)
    good = []
    u, v, r, t = b.T
    area = (r - u) * (t - v)
    for c in chars:
        x, y, w, h = c["bbox_px"]
        a = np.clip(np.minimum(x + w, r) - np.maximum(x, u), 0, None)
        d = np.clip(np.minimum(y + h, t) - np.maximum(y, v), 0, None)
        good.append(3 * a * d >= w * h + area)
    prev = np.zeros(len(b) + 1, dtype=int)
    for g in good:
        cur = prev.copy()
        cur[1:] = np.maximum.accumulate(np.maximum(prev[1:], prev[:-1] + g))
        prev = cur
    assert prev[-1] == len(pairs)
    p = q = -1
    for i, j in pairs:
        assert i > p and j > q and good[i][j]
        p, q = i, j
    return dict(pairs)


@lru_cache
def basis(n):
    s = 8
    while s * s < n:
        s *= 2
    ar = np.arange(s)
    parity = np.array([i.bit_count() % 2 for i in ar], np.uint8)
    return np.packbits(parity[ar[:, None] & ar], axis=-1).tobytes(), s


def reproduce(d, book):
    lookup, side = basis(len(book))
    side_len = side // 8

    def part(u):
        return lookup[u * side_len : (u + 1) * side_len]

    ids = {c: i for i, c in enumerate(book)}
    expected = b"".join(part(ids[v] // side) + part(ids[v] % side) for v in d["text"])
    assert emit.b64decode(d["address"]) == expected


def reading(chars, answers, keep, pairs):
    truth = [x["text"] or "" for x in chars]
    txt = clean("".join(truth))
    readout = clean("".join(c if chosen else "\ufffc" for c, chosen in zip(answers, keep, strict=True)))
    hi = {k for k, t in enumerate(truth) if len(t) == 1 and ord(t) >= 65536}
    labeled = {k for k, j in pairs.items() if keep[j]}
    right = {k for k in labeled if truth[k] == answers[pairs[k]]}
    n = len(answers)
    return Counter(
        pages=1,
        reference=len(txt),
        emitted=n,
        assigned=sum(keep),
        all=len(chars),
        edit=edits(txt, readout),
        same=int(txt == readout),
        false=sum(keep) - len(right),
        all_right=len(right),
        all_ordered=len(pairs),
        high=len(hi),
        high_ordered=len(hi & pairs.keys()),
        high_named=len(hi & labeled),
        high_right=len(hi & right),
    )


def run(pin, ext):
    t = time.perf_counter()
    cg = cpu()
    if not __debug__ or sha(grade.RESULT) != pin or CHECK.exists():
        raise ValueError("missing score or duplicate")
    result = read(grade.RESULT)
    assert (
        result["producer"] == sha(grade.__file__)
        and result["freeze"] == ext
        and result["seed"] == 848117
    )
    meta, rows, book = emit.authenticate(ext)
    assert result["arm"] == meta["arm"] and result["selection"] == meta["choice"]
    selection = fit.read(fit.CHOICE)["policy"]
    ledger = load_rows(grade.LEDGER, result["ledger"])
    entries = fit.corpus.certify(fit.INVENTORY)["assignment"]
    raw = (
        v["chars"]
        for m, v in zip(entries, fit.corpus.rows(["chars"]), strict=True)
        if m["row"] == m["original"] and m["split"] == "test"
    )
    tallies = defaultdict(lambda: defaultdict(Counter))
    wire = position = n = 0
    changed = Counter()
    for page, chars, account in zip(rows, raw, ledger, strict=True):
        group = page["group"]
        assert (
            page["id"] == account["id"]
            and group == account["group"]
            and page["source"] == account["source"]
        )
        pairs = aligned(chars, page["rect"], account["matches"])
        position += len(pairs)
        for name in (*emit.ACTIVE, "selective"):
            i = meta["arm"] if name == "selective" else name
            d = page["arms"][i]
            if name not in ("selective", "archived"):
                reproduce(d, book[: meta["studies"][i]["size"]])
                wire += len(d["text"])
            mask = d["mask"] if name == "selective" else [True] * len(d["text"])
            z = reading(chars, d["text"], mask, pairs)
            assert all(v == account["counts"][name][k] for k, v in z.items())
            tallies[name][group].update(z)
        n += 1
        main = page["arms"][meta["arm"]]
        for obs, flo, rot in zip(
            main["text"], page["arms"]["float"]["text"], page["arms"]["shuffled"]["text"], strict=True
        ):
            changed["int8_disagreements"] += int(obs != flo)
            changed["permuted"] += int(obs != rot)
    assert n == 112 and position == 21912 and wire == 7 * meta["crops"]
    assert changed["int8_disagreements"] == result["changes"][meta["arm"] + "-float"]
    assert changed["permuted"] == result["changes"][meta["arm"] + "-shuffled"]
    assert selection["arm"] == meta["arm"]
    order = sorted(tallies["archived"])

    def rate(a):
        return [u["edit"] / u["reference"] for u in (tallies[a][k] for k in order)]

    base = rate("archived")
    bootstrap = np.random.Generator(np.random.PCG64(848117)).integers(0, 4, (10000, 4))
    frequencies = np.vstack([np.bincount(ids, minlength=4) for ids in bootstrap])
    drift = 0.0
    for label in tallies:
        sums = Counter()
        for book_id in order:
            sums.update(tallies[label][book_id])
        assert all(v == result["totals"][label][k] for k, v in sums.items())
        a = rate(label)
        assert a == result["edits"][label]["by_group"]
        samples = frequencies @ (np.array(base) - np.array(a)) / 4
        bounds = np.quantile(samples, [0.025, 0.975])
        drift = max(drift, np.max(abs(bounds - result["paired"][label]["bounds"])).item())
    assert drift < 1e-12
    w = meta["arm"]
    forced = result["totals"][w]
    selected = result["totals"]["selective"]
    offer = (
        forced["high_right"] * 4 >= 4822
        and sum(rate(w)) < sum(base)
        and sum(a < b for a, b in zip(rate(w), base, strict=True)) >= 3
    )
    auto = (
        offer
        and 10 * selected["high_right"] >= 9 * selected["high_named"] > 0
        and 2 * selected["high_right"] >= forced["high_right"]
        and 10 * selected["all_right"] >= 9 * selected["assigned"]
    )
    assert (offer, auto) == (result["decision"]["offer"], result["decision"]["name"])
    write(
        CHECK,
        dict(
            freeze=ext,
            result=pin,
            code=sha(__file__),
            pages=n,
            crops=meta["crops"],
            matched=position,
            verified_addresses=wire,
            checked_edits=len(tallies) * n,
            changes=changed,
            intervals=len(tallies),
            worst_drift=drift,
            offer=offer,
            name=auto,
            cost=receipt(cg, t),
        ),
    )
    print(sha(CHECK), offer, auto, changed)


if __name__ == "__main__":
    run(*sys.argv[1:])
