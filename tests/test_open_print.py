"""The training/development firewall also works off alignment boundaries."""

import io
import itertools
from hashlib import sha256
from zipfile import ZipFile

from PIL import Image

from research.open_reading import corpus as d, reserve as r


def test_exact_47():
    v = "".join(chr(0x4E00 + i) for i in range(141))
    scan = d.Overlap([v, v, "short"])
    for i, j in itertools.product(range(48), repeat=2):
        assert scan.matches("X" * j + v[i : i + 47])
        assert not scan.matches("X" * j + v[i : i + 46] + "X")
    assert not d.Overlap([v[:39], v[39:]]).matches(v[:80])
    assert d.Overlap(["A" * 48 + "a" * 47]).matches("a" * 55)


def test_nested_answers_and_punctuation():
    x = {"question": "What?", "answers": [dict(text="Han"), dict(text="漢")], "id": "a"}
    assert d.decode("Han 漢 Han", x, "en")["locs"] == [(0, 3), (4, 5), (6, 9)]
    assert d.clean("  ＸＹ　Ｚ' \u00ad “Hi” ") == """XY Z' "Hi" """.strip()
    assert d.normalized("The  River?", "en") == "river"
    assert d.normalized("名字 “雨” ？", "zh") == "名字雨"
    assert d.all_locations("zzzz", ["zz", "z" * 97]) == [(0, 2), (1, 3), (2, 4)]
    assert not d.disjoint(
        dict(q="A", locs=[(1, 3)], gold=["bc"]),
        dict(q="B", locs=[(2, 4)], gold=["cd"]),
        "en",
    )


def test_course_and_donor_are_page_bound(monkeypatch):
    def paper(lang, part):
        for i in range(12):
            source = "A red kite and a blue ball " + str(i) + "."
            yield (
                str(i),
                str(i // 3),
                source,
                [
                    dict(
                        id=f"{i}a",
                        question="What colour was the kite?",
                        answers=[dict(text="red")],
                    ),
                    dict(
                        id=f"{i}b",
                        question="What colour was the ball?",
                        answers=[dict(text="blue")],
                    ),
                ],
            )

    monkeypatch.setattr(d, "pages", paper)
    counts, chosen = r.choose("en", (d.Overlap([]), set(), set()))
    assert counts["used"] == 12
    assert len({p["group"] for p in chosen[:4]}) == 4
    groups = {p["pid"]: p["group"] for p in chosen}
    assert all(p["group"] != groups[p["donor"]] for p in chosen)
    targets, manifest, seen = [], [], []
    b = io.BytesIO()
    r.render(chosen[:2], b, manifest, targets, seen)
    assert len(seen) == len(targets) == len(manifest) == 2
    assert not any("red" in str(x) for x in seen[0]["items"])
    with ZipFile(b) as z:
        assert len(z.namelist()) == 4
        for name in z.namelist():
            raw = z.read(name)
            assert name == sha256(raw).hexdigest() + ".png"
            image = Image.open(io.BytesIO(raw))
            assert image.getextrema() == (0, 255) and not image.info
