"""Bounded visual decoding and a schedule check by subset enumeration."""

import itertools as it
from dataclasses import replace
import random
from hashlib import sha256
import pytest
from equisymbol import picture_register as reg, sign_register as s
from radial.stream_folio import Glyph, Folio


def sizes(k):
    raw = sha256(k.to_bytes(4, "little")).digest()[: 4 * (1 + k % 8)]
    return Glyph(1, len(raw) // 4, raw)


BOOK = s.Vocabulary([sizes(i) for i in range(95)])


def brute(labels, sizes, count):
    # Test every choice of which draws are covered by an earlier retention.
    events = []
    for i, x in enumerate(labels):
        if x is None or x not in labels[:i]:
            continue
        events.append((max(j for j in range(i) if labels[j] == x), i, sizes[x]))
    best = 0
    for selected in it.product([False, True], repeat=len(events)):
        keep = [e for x, e in zip(selected, events, strict=True) if x]
        if all(
            sum(a <= t < b for a, b, _ in keep) <= count for t in range(len(labels))
        ):
            best = max(best, sum(w for _, _, w in keep))
    return best


def test_weighted_optimum():
    for q in it.product([0, 1, 2], repeat=6):
        for k in range(3):
            w = [29, 5, 1]
            t = reg.fit(q, w, k)
            assert reg.audit(q, w, t, k) <= k
            assert brute(q, w, k) == t.saved
    rng = random.Random(30270927)
    for _ in range(180):
        q = [rng.choice([0, 1, None, 2, 3]) for j in range(10)]
        k = rng.randrange(4)
        w = [rng.randrange(1, 32769) for j in range(4)]
        t = reg.fit(q, w, k)
        assert reg.audit(q, w, t, k) <= k and t.saved == brute(q, w, k)


def test_cost_not_count_and_reject_forged_plan():
    q = [0, 1, 1, 2, 2, 0]
    p = reg.fit(q, [100, 11, 15], 1)
    assert p.saved == 100 and p.keep == (True, False, False, False, False, False)
    assert reg.audit(q, [100, 11, 15], p, 1) == 1
    for t in (
        replace(p, prices=(0,) * 6),
        replace(p, saved=101),
        replace(p, keep=(True, True, False, False, False, False)),
        replace(p, keep=(False, False, False, False, False, True)),
    ):
        with pytest.raises(ValueError):
            reg.audit(q, [100, 11, 15], t, 1)


def test_signed_radius_and_balanced_expansion():
    rng = random.Random(28971)
    assert len(s.ROWS) == 128
    assert all((x ^ y).bit_count() == 64 for x, y in it.combinations(s.VALUES, 2))
    for i, x in enumerate(s.VALUES):
        assert x.bit_count() + (x ^ ((1 << 128) - 1)).bit_count() == 128
        mask = sum(1 << j for j in rng.sample(range(128), 31))
        assert s.correct((x ^ mask).to_bytes(16, "big")) == (i, 31)
    # Exactly halfway between the two first orthogonal rows.
    diff = s.VALUES[0] ^ s.VALUES[1]
    half = diff & ((1 << 64) - 1)
    with pytest.raises(ValueError):
        s.correct((s.VALUES[0] ^ half).to_bytes(16, "big"))


def test_forced_and_multiple_orders():
    v = Folio(tuple(sizes(i) for i in [1, 2, 100, 40, 100, 100, 1, 41, 111, 20, 100]))
    for f in ([], [1], [0, 1, 6], list(range(len(v)))):
        reply = s.pack(v, unknown=f, book=BOOK)
        wanted = tuple(
            i for i, k in enumerate(v.cells) if i in f or k not in BOOK.glyphs
        )
        ok = s.unpack(reply.payload, book=BOOK)
        assert ok.folio == v and ok.unknown == wanted and ok.peak == reply.peak
        assert sum(ok.errors) == 0
        changed = bytearray(reply.payload)
        for j in range(len(v)):
            i = s.HEADER.size + 16 * j
            for p in range(31):
                changed[i + p // 8] ^= 1 << (p % 8)
        ok2 = s.unpack(bytes(changed), book=BOOK)
        assert ok2.folio == v and ok2.unknown == wanted and ok2.errors == (31,) * len(v)


def test_many_shapes_and_new_slots():
    # Two disjoint 40-picture families require retirement and re-use.
    groups = [list(range(130, 170)), list(range(180, 220))]
    v = Folio(tuple(sizes(i) for k in groups for i in k * 2))
    chosen = s.pack(v, book=BOOK)
    assert chosen.peak == 32 and chosen.loads == 96 and chosen.distinct == 80
    assert chosen.unbounded < len(chosen.payload) < chosen.recent == chosen.literal
    out = []
    n, e, peak = s.receive(chosen.payload, out.append, book=BOOK)
    assert peak == 32 and tuple(out) == v.cells and len(n) == len(e) == 160
    assert s.unpack(s.pack(Folio(()), book=BOOK).payload, book=BOOK).folio.cells == ()


def test_noncanonical():
    v = s.pack(Folio((sizes(777),)), book=BOOK).payload

    def envelope(inner):
        return s._header(BOOK.key, 1, inner) + inner

    inner = v[s.HEADER.size :]
    for z in (
        v + b"u",
        v[:-1],
        bytes(69),
        b"fail",
        envelope(inner + b"a"),
        envelope(inner[:-2]),
        envelope(inner[:16] + b"\x02" + inner[17:]),
        envelope(s.ROWS[96] + inner[16:]),
        envelope(s.ROWS[96] + b"\x01" + inner[17:]),
        envelope(s.ROWS[4] + b"\x01"),
    ):
        with pytest.raises(ValueError):
            s.unpack(z, book=BOOK)
    with pytest.raises(ValueError):
        s.unpack(v, book=s.Vocabulary(BOOK.glyphs[::-1]))
    with pytest.raises(ValueError):
        s.pack(Folio((sizes(0),)), unknown=[1], book=BOOK)


def test_original_scanner_compatibility():
    import torch
    import numpy as np
    from equisymbol import scan_plane as plane

    raw = np.frombuffer(b"".join(s.ROWS), np.uint8)
    rows = torch.tensor(np.unpackbits(raw).reshape(128, 128), dtype=torch.int8) * 2 - 1
    assert torch.equal(plane.directions(), rows[:96])
    assert plane.terminal(rows) == plane.NAMES + plane.UNKNOWN * 33
