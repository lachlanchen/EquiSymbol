import pytest
from PIL import Image
from radial.stream_plate_consensus import Spot, Consensus, ConsensusCamera, combine, undo
from research.choose_stream_consensus import select


def test_missing_view_has_zero_confidence():
    a = Spot((10, 0, 20, 20), 0.9)
    b = Spot((12, 0, 22, 20), 0.6)
    c = combine([(a,), (b, b), ()])
    assert c.boxes.tolist() == [[11, 0, 21, 20]]
    assert c.average.tolist() == pytest.approx([0.5])
    assert c.pool(0.5)[0].score == pytest.approx(0.7)
    assert c.pool(0)[0].score == 0.9


def test_distinct_one_box_anchors_across_the_picture():
    ss = tuple(Spot((x, 1, x + 3, 8), 0.6) for x in range(0, 768, 7))
    result = combine([ss, ss, ss, ss]).pool(1)
    assert result == ss
    assert combine([(), (), ()]).pool(0) == ()
    assert undo(undo(ss, 800), 800) == ss


def test_overlap_and_rounding():
    a = Spot((6, 2, 10, 7), 0.8)
    b = Spot((9, 2, 13, 7), 0.8)
    z = combine([(a,), (b,), ()])
    assert len(z.pool(1)) == 2
    assert z.average.tolist() == pytest.approx([0.8 / 3] * 2)
    assert not Consensus(3, 1.0, 0.45).apply([(a,), (b,), ()])
    original = Image.new("L", (64, 16), 89)

    class Simple:
        def locate(self, pics):
            return [(a, b)]

    out = ConsensusCamera(Simple(), Consensus(3, 1.0, 0.45)).inspect(original)
    assert out.spots == (a, b)


def test_selection_and_limits():
    with pytest.raises(ValueError):
        Consensus(5, 1.0, 0.15)
    a = dict(original=dict(f1=0.81), score=0.85, pixels=10, fraction=0.5, cut=0.4)
    b = dict(a, score=0.8505, pixels=15)
    c = dict(a, original=dict(f1=0.799), score=0.92)
    assert select([a, b, c], 0.81) == a
    assert select([c], 0.81) is None
