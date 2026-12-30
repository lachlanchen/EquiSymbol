from io import BytesIO
import numpy as np
from PIL import Image

from research.reading_volume import reserve as r, print_pages as paper


def test_source_matching_every_phase():
    rng = np.random.default_rng(124)
    text = "".join(chr(i) for i in rng.integers(0x4E00, 0x9FA1, 2500))
    body = r.norm(text)
    screen = r.Screen([dict(body=body, questions=[])])
    assert len(body) == 2500
    for i in range(0, 96):
        passage = "abc" + body[i : i + 47] + "xyz"
        assert list(screen.hits(passage, set())) == [(0, i, 3)]
        assert not list(screen.hits(passage[:49], set()))
    assert list(screen.hits(body[-47:], set())) == [(0, len(body) - 47, 0)]
    assert list(screen.hits(body[:47], set())) == [(0, 0, 0)]


def test_typeset_boundaries_and_replay():
    case = paper.Type()
    source = r.clean("生機\nwith whitespace.  " * 231)
    pages = list(case.draw(source))
    assert len(pages) > 1 and pages == list(case.draw(source))
    a = 0
    for lines, b in pages:
        assert len(lines) <= 32 and lines[-1][1] - a <= 3200
        for left, right in lines:
            assert left == a and a < right
            a = right
        with Image.open(BytesIO(b)) as img:
            assert img.size == paper.SIZE and img.getextrema() == (0, 255)
    assert len(source) == a
