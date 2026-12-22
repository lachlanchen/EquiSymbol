from random import Random
from research.fallible_writing import fit, replay, decision, envelope
from equisymbol.visual_dialogue.fallible_writing import Channels, LEVELS


def test_integer_half():
    assert fit.hit([0, 0, 2, 2], [0, 0, 2, 1])
    assert fit.hit([0, 0, 2, 2], [0, 0, 2, 1]) == fit.hit([0, 0, 2, 1], [0, 0, 2, 2])
    assert not fit.hit([1, 0, 3, 2], [0, 0, 2, 2])
    assert not fit.hit([2, 2, 3, 3], [0, 0, 1, 1])


def test_jump():
    rng = Random(20261222)
    for n in (1, 2, 4, 12, 96):
        for i in range(32):
            a = [rng.uniform(-32, 0) for _ in range(n)]
            b = [rng.uniform(-1, 1) for _ in range(n)]
            q = Channels.observe(a, b)
            for norm in (True, False):
                u = q.constant() if norm else q
                x = list(replay.jump(replay.lines(a, b, norm)))
                actual = [(p.first, p.last, p.site) for p in envelope.envelope(u)]
                assert actual == x
    assert list(replay.jump([(2, 2), (3, 1), (1, 3)], 10)) == [
        (0, 4, 1),
        (5, 5, 0),
        (6, 10, 2),
    ]


def test_revision():
    x = Channels((2, 3), (6, 1))
    y = Channels((4, 1), (6, 1))
    greedy = [dict(text="Blue", end=True), dict(text="Green", end=True)]
    o = decision.read(x, y, 0, LEVELS, "GREEN", True, greedy)
    assert o["map"] == (0, False) and o["combined"] == o["return"] == (1, False)
    assert o["exchanged"] == (0, False)
    assert o["compose"] == (1, False) and o["always_map"] == (0, True)
    assert not o["always_return"][1]
    assert decision.read(x, y, LEVELS, 0, "GREEN", True, greedy)["compose"] == (0, True)
    assert not any(
        ch for _, ch in decision.read(x, y, LEVELS, 0, "绿", True, None).values()
    )
