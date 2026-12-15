"""Check the archival cache on synthetic pixels and all declared threshold boundaries."""

from PIL import Image
from radial.stream_deictic import Pointer, Reader
from radial.stream_folio import Folio, Glyph
from research.line_binding import measure, history, score


def test_image_cache(monkeypatch):
    import torch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        monkeypatch.setattr(measure, "load", lambda _: {m: Pointer(Reader()) for m in measure.ALL})
        bank = history.Cache(None)
    tape = Folio(tuple(Glyph.from_image(Image.new("L", (5, 6), color=k)) for k in range(8)))
    before = bank(tape, "left")
    assert bank(tape, "right") == before
    flipped = Folio(tape.cells[::-1])
    bank(flipped, "other")
    assert bank.stats["network_calls"] == 10 and bank.stats["checked_uncached"] == 15
    assert len(bank.features) == 8


def test_actual_two_points():
    def counts(n, loss):
        return {"parent": {"calls": n, "matched": n}, "transport": {"matched": n - loss}}

    assert score.drop_ok(counts(50, 1))
    assert score.drop_ok(counts(256, 5))
    assert not score.drop_ok(counts(256, 6))
    assert score.drop_ok(counts(128, 2))
    assert not score.drop_ok(counts(128, 3))
    assert score.drop_ok(counts(2048, 40))
    assert not score.drop_ok(counts(2048, 41))


def test_recount_three_strata_and_opposite_face_effects():
    from research.line_binding import recount
    from research.line_binding import score
    import numpy as np

    rng = np.random.default_rng(8)
    data = []
    obs = {}
    for g in recount.STRATA:
        for i in range(128):
            rank = f"{g}-{i}"
            for e, f in score.VIEWS:
                bits = list(map(int, rng.integers(0, 2, 5)))
                obs[g, rank, e, f] = bits
                data.append(
                    dict(
                        group=g,
                        rank=rank,
                        face=f,
                        eye=e,
                        scores={
                            m: dict(calls=1, valid=1, matched=v, visible=1, equal_length=1)
                            for m, v in zip(measure.ALL, bits, strict=True)
                        },
                    )
                )
    stats = score.summarize(data)
    verified = recount.paired(obs, stats)
    assert verified["intervals"] == 60
    assert verified["max_error"] < 1e-12
