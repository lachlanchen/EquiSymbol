import json
from types import SimpleNamespace as Box
import pytest
from radial.stream_folio import Folio
from radial.ilm.tokens import lexicon
from equisymbol import story_app as app, story_card as card
from research.parallel_stories import grade


def test_terminal_actions_and_drawing_steps():
    b = Box(
        actions={1: (3, 7), 2: (3,), app.law.END: ()}, cells_for=lambda ids: tuple(ids)
    )
    raw = [(i, -1.0, -2.0, -1.3, 0.25) for i in (1, 2, 1, app.law.END)]
    v = app.strip_author.finish(b, raw)
    assert [(r["start"], r["end"]) for r in app.ledger(b, v)] == [
        (0, 2),
        (2, 3),
        (3, 5),
        (5, 5),
    ]
    forged = Box(trace=v.trace, surface=(1,), stop="eos")
    with pytest.raises(ValueError):
        app.ledger(b, forged)


def test_unequal_films_donor_and_missing():
    def mock(text, arm="author", stop="eos"):
        rec = dict(stop=stop, proposed=dict(text=text))
        return grade.grade(
            dict(artifacts=dict(record=dict(answer=rec, controls={arm: rec}))),
            arm,
            ["Blue moon", "Child"],
        )

    blank = grade.grade({}, "author", ["anything"])
    assert not blank["valid"] and not mock("Child", stop="cap")["exact"]
    assert mock("Blue moon.", stop="eos")["exact"]
    partial = mock("Blue blue moon")
    assert partial["f1"] == 0.8 and not partial["exact"]
    good = mock("Child")
    rows = []
    for j in [*range(24), 0]:
        t = {f"{k}_{name}": blank for k in grade.e.MODES for name in grade.e.NAMES}
        t.update(first_author=good if j else blank, second_author=good)
        rows.append(dict(movie=j, scores=t, compatible=True))
    result = grade.summarize(rows)
    assert result["paired"]["first-root"]["mean"] == 23 / 25
    assert result["paired"]["first-root"]["film_macro"] == 23 / 24
    assert result["both"]["author"]["exact"] == 23
    assert result["gates"]["paired"] and not result["qualifies"]


def example():
    files = {}

    def ink(s):
        return Folio.typed(s, lexicon().alphabet.spelling.tiles).strip_labels()

    page = ink("Sunlight")
    question = ink("What?")
    a = ink("</script> &")
    docs = {
        k: app.traces.exposed(files, k, None, f, f)
        for k, f in (("page", page), ("question", question))
    }
    control = app.traces.quote(
        files,
        Box(
            visible=page,
            source=page,
            word=None,
            left=0,
            right=len(page),
            probability=0.8,
        ),
    )
    out = app.io.packet("answer", files, a)
    strips = [
        dict(
            start=j,
            end=j + int(j < len(a)),
            action=123,
            terminal=j == len(a),
            language_ln=-0.25,
            guided_ln=-0.27,
            mixture_ln=-0.26,
        )
        for j in range(len(a) + 1)
    ]
    record = dict(
        mode="mixed",
        documents=docs,
        answer=dict(proposed=out, strips=strips, stop="eos"),
        unknown=0,
        controls=dict(root=control),
    )
    return app.Response(record, files)


def test_private_card_separates_picture_and_words(tmp_path):
    sample = example()
    response = sample.summary()
    out = tmp_path / "directory"
    sample.save(out)
    data = (out / "index.html").read_text()
    assert response["text"] == "</script> &" and "&lt;/script&gt; &amp;" in data
    assert data.count("</script>") == 1
    assert data.count("data:image/png;base64,") == 6
    assert json.loads((out / "trace.json").read_bytes())["unknown"] == 0
    with pytest.raises(FileExistsError):
        sample.save(out)
    sample.files["answer.eqg"] = sample.files["page.eqg"]
    with pytest.raises(ValueError):
        card.render(sample)
