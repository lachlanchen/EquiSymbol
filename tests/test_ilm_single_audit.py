"""Reconstruct binary masses without using the decoder's grouping implementation."""

import json
from copy import deepcopy
from itertools import product
from math import log

import numpy as np
import pytest

from equisymbol import one_law as law
from equisymbol.one import Evidence
from radial.stream_folio import Glyph
from research.glyph_law.single import emit, score, recount


def test_registration():
    assert emit.sha(emit.PUBLIC / "protocol.md") == emit.PLAN


def data(seed, all_equal=False, width=173):
    rng = np.random.default_rng(seed)
    stamps = [bytes(i.to_bytes(2, "big") * 128) for i in range(width)]
    bank = law.Bank(stamps)
    inv = recount.Inventory(stamps)
    a = Glyph(1, 1, b"\x21\x33\x44\xff").anonymous()
    b = law.square(stamps[42])
    c = law.square(stamps[11])
    positions = [1, a, b, c, b, 2, c, a, 3]
    source = [(i, p) for i, p in enumerate(positions) if isinstance(p, Glyph)]
    n = len(source)
    raw = rng.standard_normal(len(stamps) + n + 3) * 3
    if all_equal:
        raw.fill(0)
    raw -= np.logaddexp.reduce(raw)
    draw, onset, ctrl = np.split(raw, [len(stamps), len(stamps) + n])
    short = onset - rng.exponential(2, n)
    if all_equal:
        short = onset.copy()
    closed = []

    def stop(routes):
        values = tuple(log(0.5) if all_equal else -rng.exponential(1.8) for _ in routes)
        closed.append(tuple(zip(routes, values, strict=True)))
        return values

    d = law.decide(bank, tuple(source), draw, onset, short, ctrl, stop)
    return inv, positions, a, d, Evidence(draw, onset, short, ctrl, tuple(closed))


def test_independent_probabilities(tmp_path):
    outcomes = []
    for seed in range(40):
        inv, pages, target, d, evidence = data(seed, seed == 0)
        with (tmp_path / "raw.bin").open("w+b") as f:
            row = dict(page="form", raw=emit.save(f, evidence), decision=emit.block(d))
            copy = json.loads(json.dumps(row, allow_nan=False))
            f.seek(0)
            outcome, work, info, err, norm = recount.independent(inv, pages, copy, f, target)
            assert outcome == score.hits(copy["decision"], target)
            assert work == score.grade(copy, "form", target, 0)["cost"]
            assert info["target_multiple"] and not info["target_in_drawings"]
            assert err < 1e-10 and norm < 1e-10
            outcomes.append(d.unrestricted)
            if seed == 0:
                assert d.answer is None and d.inspected == 64
            for changed in ("unrestricted", "log", "order", "pixel"):
                wrong = deepcopy(copy)
                t = wrong["decision"]
                if changed == "unrestricted":
                    t[changed] = not t[changed]
                elif changed == "log":
                    t["leading"]["logp"] += 0.9
                elif changed == "order":
                    wrong["raw"]["stops"][0].reverse()
                else:
                    t["prefix"]["pixels"] = "AAAA"
                f.seek(0)
                with pytest.raises(AssertionError):
                    recount.independent(inv, pages, wrong, f, target)
    assert any(outcomes) and not all(outcomes)


def test_binary_alignment_at_release_size(tmp_path):
    inv, positions, mark, d, e = data(1321, width=37729)
    with (tmp_path / "release.bin").open("w+b") as f:
        row = dict(page="form", raw=emit.save(f, e), decision=emit.block(d))
        assert f.tell() == 8 * (37729 + 6 * 2 + 3)
        copy = deepcopy(row)
        copy["raw"] = emit.save(f, e)
        f.seek(0)
        with pytest.raises(AssertionError):
            recount.independent(inv, positions, copy, f, mark)
        for address in (row, copy):
            compared = recount.independent(inv, positions, address, f, mark)
            assert compared[0] == score.hits(row["decision"], mark)
            assert compared[1] == score.grade(row, "form", mark, 0)["cost"]
        assert not f.read(1)


def example(rng):
    return dict(
        hits={k: int(rng.random() < 0.68) for k in score.RULES},
        cost=dict(stopped=1, looked=8, conditional=10),
    )


def test_resampling_recounts_full_panel():
    rows = []
    rand = np.random.default_rng(8547)
    start = 0
    for label, n in score.STRATA.items():
        for i, side, blank, mode in product(range(n), (0, 1), (0, 1), ("exchange", "pictures")):
            rank = start + i
            rows.append(
                dict(
                    id=f"{rank}/{side}/{mode}/{blank}",
                    group=rank,
                    mode=mode,
                    side=side,
                    blank=blank,
                    instances=1,
                    track=label,
                    arms={a: example(rand) for a in emit.ARMS},
                )
            )
        start += n
    rand.shuffle(rows)
    entry = score.summary(rows)
    assert recount.verify_stats(rows, entry) == 80
    entry["arms"]["switch"]["separate/en"]["contrasts"]["single"]["all_four"]["gains"] += 1
    with pytest.raises(AssertionError):
        recount.verify_stats(rows, entry)
    for row in rows:
        sub = row["arms"]["shared"]
        sub["hits"]["completed"] = 1 - row["blank"]
        sub["hits"]["single"] = 0
    passed = score.summary(rows)
    assert passed["passed"]
    assert recount.verify_stats(rows, passed) == 80
    for row in rows[:73]:
        row["arms"]["shared"]["cost"]["stopped"] = 0
        row["arms"]["shared"]["hits"]["completed"] = 0
    failed = score.summary(rows)
    assert not failed["gates"]["resolved"] and not failed["passed"]
    assert recount.verify_stats(rows, failed) == 80
