from io import BytesIO

from PIL import Image
import pytest
from research.paired_fields import messages as u, project as p
from equisymbol.visual_dialogue import mixed, ink
from radial.stream_folio import Glyph


def test_roles():
    for lang in ("en", "zh", "de", "es"):
        g = dict(
            topic="passage",
            lang=lang,
            key="xy",
            images=[dict(fields=["x", "xx"]), dict(fields=["y", "yy"])],
        )
        inputs = []
        for view in u.VIEWS:
            request = u.request(
                g,
                (("Which name?", "Why?"), ("Which day?", "How?")),
                ("P", "Q"),
                view,
                False,
            )
            inputs.append(request)
            assert request[1::2] == (("Q", "P") if view.display else ("P", "Q"))
            assert view.target(g).splitlines()[0] == ("y" if view.first else "x") * (
                view.field + 1
            )
            if view.display == 0:
                assert view.target(g) == u.VIEWS[u.CROSS[view.ordinal]].target(g)
            if view.field == 0:
                assert ("Which day?" in request[2]) == bool(view.display)
        assert len(set(inputs)) == 8
    for lang in ("en", "zh"):
        for style in range(4):
            assert len({u.form(lang, style, f, d) for f in (0, 1) for d in (0, 1)}) == 4


def test_blind_schedule():
    batch = [
        dict(
            student=dict(ids=list(range(240))),
            y=[4, 8],
            view=v.ordinal,
            key="name",
            lang="en",
        )
        for v in u.VIEWS
    ]
    st = p.schedule(batch)
    assert st == [[[0, 1], [2, 3], [4, 5], [6, 7]]]
    assert p.summary(batch, st)["positions"] == 8 * 248
    with pytest.raises(ValueError):
        p.schedule(list(reversed(batch)))
    with pytest.raises(ValueError):
        p.schedule(batch[:-1])


def test_messages_use_two_unlabelled_images():
    photos = (
        Glyph.from_image(Image.new("RGB", (42, 50), "red")),
        Glyph.from_image(Image.new("RGB", (53, 60), "teal")),
    )
    for lang in ("en", "zh", "de", "es"):
        g = dict(key="sample", lang=lang, topic="passage")
        for v in u.VIEWS:
            parts = u.request(
                g,
                (("question?", "Questions"), ("在哪儿？", "何时？")),
                photos,
                v,
                False,
            )
            assert mixed.runs(mixed.splice(*parts)) == parts
    with BytesIO() as f:
        photos[0].original().save(f, format="PNG")
        assert Glyph.from_image(ink.photo(f.getvalue())) == photos[0]
