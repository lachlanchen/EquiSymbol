from hashlib import sha256
from random import Random

import pytest

from equisymbol.visual_dialogue.glyph_concordance import Concordance
from equisymbol.visual_dialogue.compact_runs import Compact, Runs


def token(number):
    return sha256(str(number).encode()).digest()


def line(sequence):
    return tuple(map(token, sequence))


def check_first(runs, pages, key):
    start, end = runs.interval(key)
    offsets = {}
    count = 0
    for i, row in enumerate(pages):
        for j in range(len(row)):
            if row[j : j + len(key)] == key:
                offsets.setdefault(i, j)
                count += 1
    assert end - start == count
    item = runs.first(key)
    if not count:
        assert item is None
        return
    assert dict(zip(*item, strict=True)) == offsets


def test_empty_and_colliding_pages():
    pages = [line(s) for s in ["", "azaa", "", "aa", "az", "a", ""]]
    x = Compact(pages)
    for k in ["a", "az", "z", "aa", "za", "zaa", "zaaa", "aaz", "?"]:
        check_first(x.posts, pages, line(k))
    # The apparent aaz would cross the end of the fourth page.
    assert x.posts.first(line("aaz")) is None
    assert x.posts.first(line("a"))[1][0] == 0
    one = Compact([()])
    assert one.select(line("aaa"), [0]).stable
    assert one.select((), [7]).winner == 0
    assert Compact([(), (), ()]).select(line("a"), [0, -9, 1]).winner == 2


@pytest.mark.parametrize("n,width", [(255, 1), (256, 2), (65535, 2), (65536, 4)])
def test_symbol_width(n, width):
    page = line(range(n))
    pages = [page, (), page[-4:]]
    runs = Runs(pages)
    assert runs.size == width
    assert runs.encoded_bytes == 32 * n + (n + 4 + 3 + 7) * width + 4 * 3 + 4 * (n + 4)
    for key in (page[-4:], page[1:8], page[-1:], page[242:250]):
        check_first(runs, pages, key)


def test_scores_paths_and_certificates():
    rng = Random(121481)
    for _ in range(35):
        pages = [
            line(rng.choices(range(5), k=rng.randrange(15)))
            for _ in range(rng.randrange(1, 17))
        ]
        a, b = Compact(pages), Concordance(pages)
        for width in (1, 3, 8):
            q = line(rng.choices(range(7), k=rng.randrange(20)))
            v = [rng.randrange(-2, 3) * 2**90 for _ in pages]
            for bonus in (True, False):
                assert a.select(q, v, width=width, bonus=bonus) == b.select(
                    q, v, width=width, bonus=bonus
                )
    for size in (1, 8, 57, 1013):
        q = line("中" * size)
        assert a.select(q, v) == b.select(q, v)


def test_reject_bad_identifiers_and_widths():
    with pytest.raises(ValueError):
        Runs([])
    with pytest.raises(ValueError):
        Runs([[1]])
    with pytest.raises(ValueError):
        Runs([[b"q"]])
    a = Compact([line("A")])
    for bad in (0, True, 2.5, 9):
        with pytest.raises(ValueError):
            a.select((), [1], width=bad)
    with pytest.raises(ValueError):
        a.select((), [])
    with pytest.raises(ValueError):
        a.select((), [3.2])


def test_footprint_reports_same_preset_without_loading_a_model(tmp_path):
    import gzip
    import json
    import hashlib

    from research.glyph_concordance.footprint import measure

    key = token("a").hex()
    data = {
        "one": {
            "pages": [[key], []],
            "queries": [
                [[key], [100, 10]],
                [[], [5, 8]],
                [[key, key], [12, 8]],
                [[], [9, 1]],
            ],
        }
    }
    path = tmp_path / "sample.gz"
    path.write_bytes(gzip.compress(json.dumps(data).encode()))
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    raw = measure(path, pin, "full")
    small = measure(path, pin, "compact")
    assert raw["calls"] == small["calls"] == 4
    assert raw["result"] == small["result"]
    assert raw["encoded_bytes"] is None and small["encoded_bytes"] == 54
    with pytest.raises(ValueError):
        measure(path, "x" * 64, "compact")
