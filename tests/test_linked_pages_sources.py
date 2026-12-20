from PIL import Image
from zipfile import ZipFile
import numpy as np
from research.linked_pages import sources as s


def blank(h, w, label):
    return Image.new("RGB", (w, h), (50, 160, label))


def test_whole_card_pixels_and_edges():
    first = blank(20, 100, 43)
    last = blank(30, 90, 84)
    card = s.stack(first, last)
    assert card.size == (100, 62)
    assert np.array_equal(np.asarray(card)[:20], np.asarray(first))
    assert np.array_equal(np.asarray(card)[-30:, :90], np.asarray(last))
    assert s.reduce_photo(card) is card
    assert s.reduce_photo(blank(2560, 732, 0)).size == (366, 1280)


def test_source_only_alternation_and_missing_member():
    rows = [dict(id=i, image=k) for i, k in enumerate([3, 3, 4, 4, 4])]
    pairs, left = s.adjacent(rows)
    assert [[x["id"] for x in r] for r in pairs] == [[0, 2], [1, 3]]
    assert left == [rows[-1]]
    assert s.adjacent(rows[:2]) == ([], rows[:2])


def test_no_training_pair_repeated():
    r = [dict(id=str(i), image=i, answer=str(i % 4)) for i in range(10)]
    pairs = list(s.make_pairs(r, 5))
    assert len({frozenset(x["id"] for x in ab) for ab in pairs}) == len(pairs) > 8
    assert all(a["answer"] != b["answer"] for a, b in pairs)


def test_real_unlabelled_photo_round_trip(tmp_path):
    mark = blank(165, 120, 13)
    with ZipFile(tmp_path / "sample.zip", "w") as z:
        bank = s.Bank(z)
        a = bank.store({"id": "a"}, mark)
        b = bank.store({"id": "b"}, mark)
        assert a["card"] == b["card"]
        assert bank.physical["cells"] == 1 and len(z.namelist()) == 1
