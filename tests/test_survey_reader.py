from dataclasses import replace
from hashlib import sha256

import pytest
from PIL import Image
from radial.stream_folio import Folio, Glyph
from equisymbol import read_visually as cli, survey_room as room
from equisymbol.visual_dialogue import surface, survey, reading, ink
from equisymbol.visual_dialogue.workspace import decoded


def answer(word):
    x = reading.spelled(word)
    pack = reading.Carrier.make(reading.lexicon(), x)
    return surface.Answer((surface.Stroke(x, "join", 1),), (77,), pack, word, "close")


def test_masks_and_reprint():
    q = reading.take("Which term is indicated?")
    printed, added = survey.request(q)
    assert added
    again, added = survey.request(reading.take(q.spelling() + survey.SUFFIX))
    assert not added
    assert ink.visual_hash(printed) == ink.visual_hash(again)
    a = reading.take(Folio((Glyph.from_image(Image.new("RGBA", (14, 28), "navy")),)))
    assert a.spelling() is None
    original, added = survey.request(a)
    assert not added and ink.visual_hash(original) == ink.visual_hash(a.picture())


@pytest.mark.parametrize("accept", [True, False])
def test_selected_surface_and_detail(tmp_path, accept):
    q = reading.take("Price?")
    p = reading.take("The two boxes cost 12 yuan.")
    answers = {"first": answer("13"), "local": answer("12")}
    key = "local" if accept else "first"
    alt = "first" if accept else "local"
    decision = dict(
        final=key, values=dict(local=0.5, detail=-0.2), action="local", accept=accept
    )
    info = dict(choice=decision, crop=[2, 2, 16, 20])
    for name, x in answers.items():
        info[name] = dict(sites=61, answer=x.record())
    result = survey.Response(
        dict(policy="s"), p, q, *survey.request(q), "adaptive", info, answers
    )
    assert result.answer == answers[key]
    with pytest.raises(ValueError):
        replace(result, trace=dict(info, choice=dict(decision, final=alt)))
    target = tmp_path / "new"
    record = result.save(target)
    assert all(
        sha256((target / f).read_bytes()).hexdigest() == v
        for f, v in record["files"].items()
    )
    assert (
        reading.opaque((target / "answer.eqg").read_bytes())
        == answers[key].displayed.ink
    )
    assert reading.folder(target / "question").glyphs == q.glyphs
    shown = room.present(result)
    assert decoded(shown["others"][0]["stream"]) == answers[alt].displayed.payload
    crop = reading.opaque(decoded(shown["detail"]["stream"])).cells[0].original()
    assert (
        crop.convert("RGB").tobytes()
        == p.picture().crop(info["crop"]).convert("RGB").tobytes()
    )
    with pytest.raises(FileExistsError):
        result.save(target)


def test_cli():
    assert cli.arguments(["--text", "Hello", "--out", "unused-name"]).parts == [
        ("--text", "Hello")
    ]
    for extra in [
        ["--short", "adaptive"],
        ["--choose", "printed", "--option", "x"],
        ["--option", "a"],
    ]:
        with pytest.raises(SystemExit):
            cli.arguments(
                ["--text", "Hi", "--out", "unused-name", "--page", "u", *extra]
            )
    assert b'data-policy="no"' in room.shell(False)
    assert b'data-policy="yes"' in room.shell(True)


def test_menu_payload_recovers_position(tmp_path):
    from equisymbol.visual_dialogue import shared_reader, diagram_reader as d
    from research.survey_reader import judge

    a = reading.take("Which set?")
    options = tuple(reading.take(k) for k in ("bus", "water", "penguin", "leaf"))
    raw = [
        dict(utilities=[float(i == (2 ^ shift)) for i in range(4)])
        for shift in (0, 2, 3, 1)
    ]
    s = d.Selection(
        2,
        reading.take("C"),
        options[2],
        d.reduce_scores([o["utilities"] for o in raw], "crossed").tolist(),
        raw,
        {},
    )
    selection = shared_reader.Selection({}, a, a, options, "crossed", s)
    where = tmp_path / "output/case"
    data = selection.save(where)
    issued = room.present(selection)
    assert issued["index"] == 2
    assert reading.opaque(decoded(issued["command"]["stream"])) == s.command.glyphs
    path = dict(
        path="case",
        manifest=judge.c.sha(where / "reply.json"),
        answer=data["files"]["answer.eqg"],
        seconds=0,
        save_check_s=0,
    )
    row, _ = judge.reopen(tmp_path, path)
    assert row["command"] == "C" and row["text"] == "penguin"
    (where / "sheet-3.png").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        judge.reopen(tmp_path, path)


def test_plate_and_vote_log(tmp_path):
    from research.survey_reader import judge

    p = reading.take("There are two places.")
    a = reading.take("How many?")
    ans = answer("2")
    r = survey.Response(
        {},
        p,
        a,
        *survey.request(a),
        "first",
        {
            "choice": dict(action="first", final="first", accept=False),
            "first": dict(sites=100, answer=ans.record()),
        },
        {"first": ans},
    )
    dest = tmp_path / "output/case"
    data = r.save(dest)
    path = dict(
        path="case",
        manifest=judge.c.sha(dest / "reply.json"),
        answer=data["files"]["answer.eqg"],
        seconds=0,
        save_check_s=0,
    )
    row, _ = judge.reopen(tmp_path, path)
    assert row["text"] == "2"
    released = [dict(id=1, answers={"first": row, "detail": dict(row, complete=False)})]
    judge.outcomes(
        choices={"01": ["２"]},
        rebuilt=released,
        key=[dict(id=1, expected="２", option=0)],
    )
    assert judge.performance(released, "first")["hits"] == 1
    assert judge.performance(released, "detail")["hits"] == 0
