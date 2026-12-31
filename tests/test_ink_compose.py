from dataclasses import replace
from PIL import Image
import pytest
from radial.stream_folio import Folio, Glyph
from equisymbol.compose import compose


def test_digit_runs_survive_reentry(tmp_path):
    a = compose("25").page
    path = tmp_path / "response.eqg"
    path.write_bytes(a.eqg)
    q = compose("A ", a, ". B ", path, ".")
    assert q.page.text == "A 25. B 25."
    assert q.boundaries == (0, 2, 4, 8, 10, 11)
    # Selecting a region returns the exact cells with no extra PNG rulers.
    assert a.framed and q.part(1) == replace(a, framed=None) == q.part(3)
    assert compose(q.page.eqg).page.ink == q.page.ink
    assert compose("一", "二").page.text == "一二"
    with pytest.raises(IndexError):
        q.part(-1)
    with pytest.raises(ValueError):
        compose(replace(a, ink=q.page.ink))


def test_join_never_uses_supplied_typing_for_a_picture():
    cell = Glyph.from_image(Image.new("RGBA", (13, 17), (3, 1, 2, 255)), text="x")
    run = Folio((cell,))
    a = compose(run).page
    twice = compose("图", replace(a, text="wrong"), " ", a.eqg)
    assert twice.page.text is twice.page.ids is None
    assert twice.part(1).eqg == twice.part(3).eqg == a.eqg
    assert all("txt" not in k and "ids" not in k for k in twice.page.files("answer"))
    assert twice.part(1).ink == run.strip_labels()


def test_malformed_or_oversized():
    for seq in ((), ("abc", ""), (b"broken",), ("明" * 4097,), ("a", None)):
        with pytest.raises(ValueError):
            compose(*seq)


def test_operation_and_operands_jointly_required():
    from research.visual_desk.linked import grade

    data = dict(
        strips={"answer": {"text": "16"}},
        action="difference",
        locations=[
            dict(start=4, stop=6, operand="31"),
            dict(start=11, stop=13, operand="15"),
        ],
    )
    bounds = (0, 4, 6, 11, 13, 19)
    assert grade(data, ("31", "15"), "16", bounds)["calculated"]
    data["locations"][1]["stop"] = 14
    score = grade(data, ("31", "15"), "16", bounds)
    assert score["numerical"] and not score["calculated"]
    data["action"] = "read"
    assert not grade(data, ("31", "15"), "16")["calculated"]
