from equisymbol.stream import main, parser, run
from PIL import Image
from radial.stream_ink_sheet import unpack
from radial.ilm.tokens import vocabulary
from radial.stream_folio import Glyph
import pytest
import json


def test_cli_stream_composes_and_roundtrips(tmp_path, capsys):
    path = tmp_path / "a.png"
    im = Image.new("RGB", (7, 9), (187, 20, 90))
    im.save(path)
    out = tmp_path / "output"
    main(
        [
            "prepare",
            "--question",
            "a",
            "--question-mark",
            str(path),
            "--question-tokens",
            json.dumps(vocabulary().encode("水")),
            "--edit-question",
            "0=山",
            "--output",
            str(out),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads((out / "result.json").read_text())
    assert result["question"]["changes"] == [0]
    v = unpack((out / "question.html").read_bytes())
    a = unpack((out / "question-observed.html").read_bytes())
    assert len(v.cells) == 3 and v.cells[0] != a.cells[0] and v.cells[1:] == a.cells[1:]
    assert v.cells[1] == Glyph.from_image(im)
    args = parser().parse_args(
        ["prepare", "--question-ink", str(out / "question.html"), "--output", str(tmp_path / "second")]
    )
    r = run(args)
    assert r["question"]["visual"] == v.fingerprint and not r["question"]["changes"]
    with pytest.raises(FileExistsError):
        run(args)


@pytest.mark.parametrize(
    "fields",
    [
        ["consult"],
        ["read"],
        ["write", "--edit-source", "0=x"],
        ["prepare", "--edit-question", "-1=x"],
        ["prepare", "--edit-question", "1=abc"],
        ["predict", "--source", "abc"],
        ["read", "--source", "def", "--reveal"],
        ["prepare", "--correction", "none"],
        ["prepare", "--sites", "0"],
    ],
)
def test_refuse_unused_switches(tmp_path, fields):
    out = tmp_path / "output"
    with pytest.raises(SystemExit):
        main(fields + ["--question", "abc", "--output", str(out)])
    assert not out.exists()
