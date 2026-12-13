"""The verification path must reject a detached picture or a forged projection."""

from base64 import b64encode
import pytest
from PIL import Image

from radial.stream_visual_answer import output
from research import check_stream_interval_browser as web


def packet(x, f):
    return dict(eqg=b64encode(x).decode("ascii"), fingerprint=f)


def test_actual_unlisted_drawing_in_answer():
    joint = web.ui.native()
    with Image.open(web.PRINTED) as im:
        g = web.Glyph.from_image(im.convert("RGBA"))
    x = joint.alphabet.spelling.render(b"AB")
    page = web.Folio((x.cells[0], g, x.cells[1]))
    source = packet(web.dumps(joint.encode(page)), page.fingerprint)
    y = output(joint, page, 1, 0.5, 0.12, "joint")
    data = y.receipt()
    assert data["left"] == 0 and data["right"] == 2
    assert data["anonymous"] == [1]
    trace = dict(selection=data, code=b64encode(y.edges).decode("ascii"))
    reply = dict(trace=trace, output=packet(y.packet, y.visual.fingerprint))
    _, answer = web.inspect(joint, source, reply)
    assert answer.cells[1].rgba == g.rgba
    data["projection"] = "a replacement"
    with pytest.raises(AssertionError):
        web.inspect(joint, source, reply)
    data["projection"] = y.visual.project()
    altered = web.Folio((x.cells[1], g, x.cells[0]))
    substitute = packet(web.dumps(joint.encode(altered)), altered.fingerprint)
    with pytest.raises(AssertionError):
        web.inspect(joint, substitute, reply)
    data["source"] = altered.fingerprint
    with pytest.raises(ValueError, match="returned pixels"):
        web.inspect(joint, substitute, reply)
