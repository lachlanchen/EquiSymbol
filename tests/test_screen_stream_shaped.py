"""Cross-document matches, UTF-8 cuts, punctuation, hash collisions, signed witnesses."""

from collections import Counter
import numpy as np
import pytest
from research import screen_stream_shaped as s
from research.stream_page_index import Index
from radial.stream_codec import START, END, LIMIT


class Bytes:
    vocabulary = tuple(bytes((i % 256,)) for i in range(LIMIT))

    @staticmethod
    def decode(ids):
        return bytes(ids).decode()


def make(texts):
    pieces = [[START, *text.encode("utf-8"), END] for text in texts]
    return Index(Bytes(), [np.array(sum(pieces, []), dtype="<u2")], width=7), list(map(len, pieces))


def sample(words):
    return Counter(tuple(words[i : i + 47]) for i in range(len(words) - 46))


def test_no_concatenation():
    distinct = "物" * 30 + "水" * 17
    middle = "42𐍈क्‍षकليعَث" + "f" * 40
    a = "As.cii-?" + middle + "１２" + "也" * 83
    texts = ["T", "物" * 30, "水" * 17, "L" * 47, a, "", "ß" * 48]
    conditions = [distinct, "l" * 47, a.lower(), middle, "也" * 50, "s" * 47, "ß" * 47, "x" * 46]
    board, sizes = make(texts)
    search = s.Screen(conditions)
    stats, hits = search.run(board, 0, [(sum(sizes[:3]), sizes[3])])
    independent = Counter()
    for text in texts[:3] + texts[4:]:
        independent.update(sample(s.panel.retained(text)))
    expect = [
        sum(n * independent[key] for key, n in sample(s.panel.retained(t)).items()) for t in conditions
    ]
    assert stats["records"] == 6 and stats["windows"] == sum(independent.values())
    assert stats["glyphs"] == sum(map(len, texts)) - 47
    assert hits[:, 0].tolist() == expect and expect[:2] == [0, 0] and expect[5] == 0 and expect[6] == 2
    assert expect[3] > 0
    checked = search.confirm(Bytes(), board.inputs[0], hits, conditions)
    assert set(checked) == {"2", "3", "4", "6"}


def test_false_hash_hit_and_strict_edges():
    # Simulate an exact digest collision. The full codepoint comparison still rejects it.
    board, sizes = make(["物" * 47])
    search = s.Screen(["物" * 47])
    search.letters[-1] = ord("別")
    stats, hits = search.run(board, 0, [])
    assert stats["hash_equal"] == 1 and stats["equal"] == hits[0, 0] == 0
    with pytest.raises(ValueError):
        search.run(board, 0, [(sizes[0] - 1, 1)])


def test_whole_spans():
    engine = s.panel.Shaper()
    paragraph = engine("office office Å")
    assert not s.panel.occurrences(paragraph, "of")
    assert not s.panel.occurrences(paragraph, "A")
    assert s.panel.occurrences(paragraph, "ffi") == [[1, 2], [6, 7]]
    assert s.panel.occurrences(paragraph, "Å") == [[10, 11]]
