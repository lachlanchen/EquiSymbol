from base64 import b64decode, b64encode
from threading import RLock
from types import SimpleNamespace

from PIL import Image
import torch
import pytest

from radial.stream_optical_words import Readings
from radial.stream_folio import Folio, Glyph
from radial.stream_selection_base import lexicon
from radial.stream_ink_sheet import unpack
from radial.stream_reading_desk import DeskReader, run, capture, select
from radial.stream_intermediate import Bridge
from radial.stream_exchange import dumps
from radial.stream_visual_answer import output


class ExampleReader:
    digest = "00" * 32
    label = "fixture"

    def observe(self, inputs):
        return [torch.arange(len(x), dtype=torch.float32)[:, None].expand(-1, 384) for x in inputs]

    def project(self, inputs, data):
        (a,) = inputs
        n = len(a)
        return [
            Readings(
                a,
                self.digest,
                "".join("木" if i[0] else "人" for i in data[0]),
                b"\0" * 4 * n,
                (1.0,) * n,
                (0.0,) * n,
            )
        ]


@pytest.fixture(scope="module")
def desk():
    _, joint = lexicon()
    model = DeskReader(Bridge(joint, ExampleReader()), None, "demo")
    return SimpleNamespace(
        agent=SimpleNamespace(guard=RLock(), joint=joint), interpretation=model, outlines=None
    )


def test_local_activation_swap_keeps_every_pixel_of_source(desk):
    history = []
    body = dict(input=dict(text="冬夏"), read="forced")
    run(desk, body, history.append)
    expected = history[-1]["details"]
    assert expected["changed"] == () and expected["assigned"] == ("冬", "夏")
    run(desk, dict(body, substitute={"at": 0, "from": 1}), history.append)
    new = history[-1]["details"]
    assert new["changed"] == (0,) and new["assigned"] == ("木", "夏")
    assert new["capture"] == expected["capture"] and new["used"] != expected["used"]
    assert new["observation"] != expected["observation"]
    run(desk, dict(body, observation=new["observation"]), history.append)
    assert new == history[-1]["details"]
    with pytest.raises(ValueError):
        run(desk, dict(body, input=dict(text="夏冬"), observation=new["observation"]), history.append)


def test_unencoded_original_answer_and_html_survive_different_proposal(desk):
    j = desk.agent.joint
    g = Glyph.from_image(Image.new("RGBA", (11, 19), (180, 70, 50, 126)), text="月")
    original = Folio((g, g))
    via = b64encode(dumps(j.encode(original))).decode()
    observed = capture(desk, dict(eqg=via))
    assert observed.cells[0].text is None
    p = j.alphabet.spelling.render("甲".encode())
    estimate = Folio((p.cells[0],) * 2)

    class Pointer:
        def select(self, q, c):
            return output(j, c, 96, 0.3, 0.2, "joint")

    d = SimpleNamespace(**vars(desk), passage=Pointer())
    r = select(d, p, observed, estimate)
    assert r["left"] == 1 and r["right"] == 2 and r["spelling"] == "甲"
    public = r["answer"]
    assert unpack(b64decode(public["html"])).strip_labels() == Folio((g,)).strip_labels()
    for kind in ("eqg", "html"):
        value = capture(d, {"sheet" if kind == "html" else "eqg": public[kind]})
        assert value.strip_labels() == Folio((g,)).strip_labels()
