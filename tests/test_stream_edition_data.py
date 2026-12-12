import numpy as np

from radial.stream_codec import V, READ, END, ASSISTANT
from radial.stream_shelf import Page
from radial.stream_edition import portfolio, entry
import research.stream_edition_data as editor


def example():
    parts = (
        dict(
            source="unihan",
            head="字",
            title="first",
            facts={"Mandarin": "zì", "definition": "character"},
            abridged=[],
        ),
        dict(
            source="glyph-origin",
            head="字",
            title="second",
            facts={"glyph origin": "unreliable…"},
            abridged=["glyph origin"],
        ),
        dict(
            source="hanziyuan",
            head="字",
            title="third",
            facts={"analysis": "example interpretation"},
            abridged=[],
        ),
    )
    return Page(
        "字",
        parts,
        tuple(
            dict(c=c, stage=s)
            for c, s in [
                ("字", "seal"),
                ("字", "oracle"),
                ("字", "oracle"),
                ("别", "bronze"),
                ("字", "liushutong"),
            ]
        ),
        "a",
    )


def test_exercises_both_orders_and_citations():
    p = example()
    visible = portfolio(p)
    assert [s["stage"] for s in visible] == ["oracle", "seal"]
    assert entry(p, visible).pieces[0] == p.text()
    plans = list(editor.exercises(p, False))
    assert plans == list(editor.exercises(p, False))
    assert len(plans) == 11
    assert {e.used for e in plans if e.kind == "pair"} == {("oracle", "seal"), ("seal", "oracle")}
    for e in plans:
        t, v = editor.bind(lambda s: tuple(s.encode()), p, e)
        assert t.prompt[-1] == READ and t.target == (*"字".encode(), END)
        assert v.prompt[-1] == ASSISTANT and v.target[-1] == END
        assert [e.images[i - V]["stage"] for i in v.target if i >= V] == list(e.used)
        if e.kind == "pair":
            assert "example interpretation [3]" in str(e.answer)
            assert "unreliable" not in str(e.answer)


def test_plain_uses_identical_roles():
    p = example()
    p = Page(p.head, p.sections, (), p.group)
    for e in editor.exercises(p, True):
        title, reply = editor.bind(lambda s: tuple(s.encode()), p, e)
        assert not reply.objects and not reply.positions
        assert (title.prompt[-1], reply.prompt[-1]) == (READ, ASSISTANT)
        assert title.target[-1] == reply.target[-1] == END


def test_schedule_preserves_every_row(monkeypatch, tmp_path):
    monkeypatch.setattr(editor, "DIR", tmp_path)
    idx = np.zeros(132, dtype=editor.DT)
    idx["prompt"] = np.arange(132) * 6 + 3
    idx["unique"][::2] = 1
    idx["reply"] = 3
    np.save(tmp_path / "fit.npy", idx)
    for k in ["u16", "u32"]:
        (tmp_path / ("fit." + k)).write_bytes(b"0" * 2048)
    data = editor.Schedule("fit")
    assert data.seal(2) == data.seal(2) != data.seal(1)
    for epoch in (1, 2, 3):
        groups = data.groups(epoch)
        assert sorted(np.concatenate(groups)) == list(range(len(idx)))
        for g in groups:
            assert len(set(idx["unique"][g])) == 1 and len(g) <= 32
            for a in data.chunks(g):
                assert len(a) * int((data.lengths[a].max() + 7) // 8 * 8) <= 8192
