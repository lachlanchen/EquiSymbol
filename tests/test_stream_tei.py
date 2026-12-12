import pytest
from io import BytesIO
from PIL import Image
from radial.stream_tei import edition, is_private, SourceError
from research.stream_mixed_material import language


def doc(s):
    return (
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>' + s + "</body></text></TEI>"
    ).encode()


def test_interlinear():
    data = BytesIO()
    Image.new("RGBA", (17, 26), (0, 1, 2, 7)).save(data, format="PNG")
    b = edition(
        doc('<p>日<lb/><g ref="#a">月</g><note>skip</note>明<g ref="#a">\U000f0022</g></p>'),
        {"a": data.getvalue()},
    )
    assert b.supplied(0) == "日月明\ufffc"
    assert b.supplied(0, private=True) == "日月明\U000f0022" and is_private("\U000f0022")
    _, joint = language()
    page = b.at(0, joint.alphabet.spelling.tiles)
    assert page.surface.project() == "日\ufffc明\ufffc"
    tape = page.tape(joint)
    assert joint.read(tape).objects == ((1, 0), (3, 0))
    assert page.surface.cells[1].text is None
    assert page.surface.cells[1].rgba == page.surface.cells[3].rgba
    assert page.surface.cells[1].original().size == (17, 26)


@pytest.mark.parametrize(
    "xml",
    [
        '<g ref="http://invalid/">文</g>',
        '<g ref="#../x">文</g>',
        '<g ref="#x">2a</g>',
        "<app/>",
        '<g ref="#missing"/>',
    ],
)
def test_bad(xml):
    b = edition(doc("<p>" + xml + "</p>"), {})
    with pytest.raises(SourceError):
        b.at(0, None)
