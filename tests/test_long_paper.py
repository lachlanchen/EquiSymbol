import hashlib
from io import BytesIO
from types import SimpleNamespace as NS

from PIL import Image, ImageDraw
import pytest
from equisymbol import (
    long_paper as lp,
    article,
    paper_reader as r,
    printed_paper as eye,
    line_capture as lc,
)


def pages(total):
    data = BytesIO()
    views = []
    for i in range(total):
        frame = Image.new("RGB", (144, 72), "white")
        ImageDraw.Draw(frame).rectangle((10 + i, 30, 112 + i // 2, 46), fill="black")
        views.append(frame)
    views[0].save(data, "PDF", save_all=True, append_images=views[1:])
    return data.getvalue()


def test_layout():
    for first, last, n in [
        (True, 4, 4),
        (1, False, 5),
        (0, 2, 5),
        (1, None, 257),
        (3, 1, 4),
        (1, 2, 1),
    ]:
        with pytest.raises(ValueError):
            lp.limits(first, last, n)
    assert lp.limits(10, None, 265) == (10, 265)


def test_drift_and_eviction():
    body = pages(8)
    archive = lp.Archive(body)
    with lp.library.pdf(body) as handle:
        for k in range(8):
            pic = lp.library.render(handle, k)
            archive[k + 1] = (pic.size, pic)
    src = archive.frame(1)
    crop = src.crop((20, 10, 110, 75))
    obs = lp.Observation(
        article.visual.paint("x"),
        None,
        archive,
        r.Address(0, page=1, rectangle=(20, 10, 110, 75)),
        hashlib.sha256(crop.tobytes()).digest(),
    )
    for n in range(2, 9):
        archive.frame(n)
    assert len(archive.pages) == 5 and 1 not in archive.pages
    assert obs.original.tobytes() == crop.tobytes() and archive.loads == 9
    archive.frame(1).putpixel((27, 13), (88, 70, 10))
    with pytest.raises(ArithmeticError):
        _ = obs.original
    with pytest.raises(ArithmeticError):
        _ = archive[1]


def test_index_has_global_addresses(monkeypatch):
    from equisymbol import page_paragraphs as regions

    body = pages(34)
    monkeypatch.setattr(
        regions, "locate", lambda frame: [regions.Panel((5, 11, 130, 55), 1, 1)]
    )

    def read(frames):
        for image in frames:
            yield lc.Block(
                lc.to_reading(image, [(1, 1, 2, 2, -1, 0)]), None, (((1, 1, 2, 2), ()),)
            )

    lines = NS(release="fake", read=read)
    base = eye.Reader(NS(camera=None, model=None), lines)
    eager = base.open(body)
    streamed = lp.open_volume(base, body)
    assert streamed.meta == eager.meta and streamed.addresses == eager.addresses
    assert streamed.views.loads == 0
    for i in (0, 31, 32, 33):
        assert streamed.index.sources[i].visual == eager.index.sources[i].visual
        assert (
            streamed.index.sources[i].original.tobytes()
            == eager.index.sources[i].original.tobytes()
        )
        assert streamed.views[i + 1][1].tobytes() == eager.views[i + 1][1].tobytes()
    partial = lp.open_volume(base, body, first=2, last=34)
    assert partial.addresses[-1].field == 32 and partial.addresses[-1].page == 34
    assert len(streamed.addresses) == 34
