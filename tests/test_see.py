from threading import RLock
from types import SimpleNamespace
from unittest.mock import patch
from io import BytesIO

from PIL import Image
import pytest

from equisymbol import see
from radial.stream_selection_base import lexicon
from radial.stream_folio import Folio, Glyph


def fixture():
    shape = Glyph.from_image(Image.new("RGBA", (14, 19), (0, 19, 70, 163)))
    ink = Folio((shape, shape))

    class Sheet:
        camera = "fixture"

        def slice(self, a, b, original=False):
            return Folio(ink.cells[a:b])

        def __len__(self):
            return len(ink)

    interface = SimpleNamespace(
        model=SimpleNamespace(open=lambda source: Sheet()),
        lock=RLock(),
        joint=lexicon()[1],
        state=object(),
        info=dict(digest="fixture"),
        vector=None,
        _ink=lambda q: ink,
        submit=lambda d: d,
    )
    return interface, ink


def test_visible_selection_and_known_boundary():
    app, ink = fixture()
    p = see.Pages(app)
    old = app.state
    common = dict(
        status="ok", stop="interval", start=0, end=2, original=ink, visual=ink
    )
    request = dict(op="see", source={"text": "Test"}, question={"text": "Q"})
    with patch.object(see.service.article_scale, "ask", return_value=common) as call:
        r = p.submit(request)
        assert r["streams"]["evidence"]["order"] == [g.digest for g in ink.cells]
        assert r["streams"]["answer"]["text"] is None and call.call_count == 1
    with patch.object(
        see.service.article_scale, "ask", return_value=dict(common, end=1)
    ):
        with pytest.raises(ValueError, match="selection"):
            p.submit(request)
    assert app.state is old and p.submit({"op": "view"}) == {"op": "view"}
    with pytest.raises(ValueError):
        p.submit(dict(request, revision="old"))


def test_samples_are_only_images_and_routes_are_separate():
    obj = SimpleNamespace(files={})
    see.attach(obj)
    assert b'href="/write" hidden' in obj.files["/see"][0]
    assert set(obj.files) == {"/see", "/see.css", "/see.js"} | {
        f"/see/{k}-{r}-{j}.{e}"
        for k in see.SAMPLES
        for j in (0, 1)
        for r, e in (("page", "png"), ("question", "jpg"))
    }
    for path, (data, kind) in obj.files.items():
        if path.startswith("/see/"):
            assert kind in ("image/jpeg", "image/png")
            with Image.open(BytesIO(data)) as p:
                assert p.mode == "L" and p.getextrema() == (0, 255)
    see.attach(obj, True)
    assert b'href="/write" hidden' not in obj.files["/see"][0]
