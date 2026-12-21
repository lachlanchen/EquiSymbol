from types import SimpleNamespace
import pytest
from equisymbol import focus_question as cli
from research.visual_subject_role import product as p


def test_question_format(tmp_path):
    assert len(list(p.cases())) == 10
    args = cli.arguments(
        [
            "--text",
            "What about ",
            "--glyphs",
            "isolated.eqg",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert args.parts == [("--text", "What about "), ("--glyphs", "isolated.eqg")]
    with pytest.raises(SystemExit):
        cli.arguments(
            ["--image", "a.jpg", "--text", "b", "--out", str(tmp_path / "two")]
        )
    with pytest.raises(ValueError):
        cli.trained("point", None)


def test_compatibility_of_inputs(tmp_path):
    # Do not run either pointer on the requested examples.
    from equisymbol.visual_dialogue import reading

    for n, (_, question, _, _) in enumerate(p.cases()):
        root = tmp_path / str(n)
        root.mkdir()
        item = reading.take(question)
        (root / "question").mkdir()
        (root / "question/glyphs.eqg").write_bytes(item.assets()["glyphs.eqg"])
        for name, value in p.requests(root, question).items():
            if name not in ("image", "text"):
                other = reading.take(
                    cli.read_illustrated.file_input("--" + name, value)
                )
                assert other.glyphs == item.glyphs


def test_outside_handling(monkeypatch):
    count = []

    def read(self, x, *, identify=True):
        count.append(identify)
        if identify:
            raise ValueError("Point outside photograph")
        return x

    monkeypatch.setattr(cli.subject.Locator, "read", read)
    marker = SimpleNamespace()
    assert cli.OpticalFocus(None, None).read(marker) is marker
    assert count == [True, False]
