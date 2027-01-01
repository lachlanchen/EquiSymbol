from hashlib import sha256
import pytest
import torch
from radial.stream_folio import Glyph
from equisymbol.ink_translation import addresses as a, pen
from research.ink_translation.emit import index, unpack_control


class Paper(a.Surface):
    def __init__(self):
        self.picture = [None, None] + [
            Glyph(12, 14, bytes([q, q, 4, 255]) * (12 * 14)) for q in (0, 19, 133, 231)
        ]
        self.names = ["", "", "早", "午", "安", "好"]
        self.inverse = {a.pixels(self.picture[i]): i for i in range(2, 6)}


def test_geometric_feedback_survives_reopening():
    atlas = Paper()
    commits = pen.Sheet(
        atlas, 2, lambda i, j, stamp: atlas.mark(3) if not (i or j) else stamp
    )
    one = commits(torch.tensor([[2], [4]]))
    assert one.tolist() == [[3], [4]]
    two = commits(torch.tensor([[5], [1]]))
    three = commits(torch.tensor([[1], [1]]))
    left, right = commits.replies(torch.cat([one, two, three], 1), 3)
    assert (
        left.text == "午好" and right.text == "安" and left.finished and right.finished
    )
    assert left.edited == 1 and right.edited == 0
    assert left.actions == (3, 5) and atlas.reopen(left.packet) == [3, 5]
    assert left.record()["packet"] == sha256(atlas.packet([3, 5])).hexdigest()
    with pytest.raises(ValueError):
        commits(torch.tensor([[5], [1]]))


def test_generated_stop_and_cap():
    sheet = pen.Sheet(Paper(), 2)
    actions = sheet(torch.tensor([[1], [5]]))
    left, right = sheet.replies(actions, 1)
    assert not left.finished and left.stop == "eos" and left.packet is None
    assert right.text == "好" and not right.finished and right.stop == "limit"
    with pytest.raises(ValueError):
        list(sheet.replies(torch.tensor([[1], [4]]), 1))


def test_other_alphabet_cannot_silently_continue():
    sheet = pen.Sheet(Paper(), 1, lambda i, j, stamp: Glyph(9, 11, bytes(9 * 11 * 4)))
    with pytest.raises(ValueError):
        sheet(torch.tensor([[5]]))


def test_preserve_camera_failures_and_singletons():
    e = dict(packet=None, runs=[], status="blank")
    f = dict(packet="aaa", runs=[1, 4, 2], status="ready")
    cases = [
        dict(panel="typeset", order="a", picture=f, typed=f),
        dict(panel="screen", order="a", picture=e, typed=f),
    ]
    keys, links = index(cases)
    assert keys == [(1, 4, 2)]
    assert [v["writer"] for v in links] == [0, 0, None, 0]
    h = unpack_control(["</s>", "<unk>", "▁Hello", "▁world", "."], [2, 3, 4, 0, 0])
    assert h.text == "Hello world." and h.stop == "eos"
