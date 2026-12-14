from base64 import b64encode, b64decode
import pytest
from PIL import Image
from radial.glyph_input import GlyphInput
from radial import stream_glance_desk as app
from radial.stream_folio import png
from radial.stream_glance_cpu import Selection
from radial.stream_edges import Edges
from radial.stream_token_marks import vocabulary
from research.stream_mixed_material import language


class AddressOnly:
    def page(self, p):
        return p.fingerprint

    def select(self, q, p, memory=None):
        assert memory is None or memory == self.page(p)
        assert p == p.strip_labels() and q == q.strip_labels()
        edge = Edges(1, 1)
        return Selection(edge.subset(p), edge.pack(), 1, 0.75, 0.20)


@pytest.fixture(scope="module")
def desk():
    return app.Excerpt(language()[1], camera=GlyphInput(), reader=AddressOnly())


def run(desk, page, names=True):
    return desk.request(dict(op="excerpt", question=[dict(text="why?")], page=page, projection=names))


def test_merge_and_lose_labels(desk):
    text = "清风长路"
    a = run(desk, [dict(text=text)])
    b = run(desk, [dict(bytes=[b64encode(bytes([v])).decode() for v in text.encode()])])
    c = run(desk, [dict(native=vocabulary().encode(text))])
    assert a["page"] == b["page"] == c["page"]
    assert a["result"] == b["result"] == c["result"]
    assert b["projection"]["text"] == "风"
    assert len(b["projection"]["origins"][0]["pieces"]) == 3
    page = app.message(desk.camera, [dict(text=text)]).visual
    for item in [dict(frame=app.io.data(page.framed(4))), dict(stream=app.io.data(app.sheet(page)))]:
        d = run(desk, [item])
        assert d["result"] == b["result"]
        assert d["projection"]["text"] is None
        assert d["projection"]["native_ids"] is None


def test_opaque_input(desk):
    mark = Image.new("RGBA", (41, 27), (205, 83, 41, 0))
    mark.putpixel((8, 20), (208, 43, 66, 128))
    r = run(desk, [dict(text="好"), dict(mark=app.io.data(png(mark))), dict(text="!")])
    assert r["projection"]["cells"] == (None,)
    assert app.unpack(b64decode(r["result"]["sheet"])).cells[0].rgba == mark.tobytes()
    assert r["result"]["packet"]["surface"] == r["result"]["ink"]
    assert run(desk, [dict(text="abc")], False)["projection"] is None


@pytest.mark.parametrize(
    "x",
    [
        dict(native=[-1]),
        dict(native=[True]),
        dict(partner=[-0.5]),
        dict(mark="!"),
        dict(text=""),
        dict(file="test.png"),
        dict(bytes=[""]),
        dict(page={}),
        dict(text="hello", native=[2]),
    ],
)
def test_inputs(desk, x):
    with pytest.raises(ValueError):
        run(desk, [x])


def test_repaint_at_original(desk):
    page = [dict(native=vocabulary().encode("清风长路"))]
    old = run(desk, page)
    patch = dict(
        bind=old["initial"], at=1, mark=app.io.data(png(Image.new("RGBA", (29, 12), (17, 99, 127, 180))))
    )
    obj = dict(op="excerpt", question=[dict(text="why?")], page=page, edit=patch, projection=True)
    result = desk.request(obj)
    assert result["page"]["ink"] != old["page"]["ink"]
    assert result["projection"]["text"] is None
    assert result["projection"]["origins"][0]["pieces"] is None
    assert result["result"]["ink"] != old["result"]["ink"]
    assert desk.request(dict(obj, edit=None))["result"] == old["result"]
    for k, v in [("at", True), ("at", -1), ("at", 4), ("bind", "wrong")]:
        with pytest.raises(ValueError):
            desk.request(dict(obj, edit=dict(patch, **{k: v})))


def test_transport_audit(desk):
    from research.verify_stream_excerpt import check, VARIANTS

    labels = ("Where?", "Where are 小方 and 小叶? \tCafe\u0301.\n")
    pair = tuple(desk.camera.inspect(s).visual for s in labels)
    record = check(desk, pair, labels, [v for v in VARIANTS if v != "partner"])
    assert record["stable"] and record["included"] and record["calls"] == 8
    assert record["fingerprint"] != record["edited"]
