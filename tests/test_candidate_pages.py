from types import SimpleNamespace as NS
from math import log

from PIL import Image
import pytest

from equisymbol.document_eye import candidate_pages as cmp, room
from ilm_client import Reader


def vote(rgb, i, v):
    return dict(
        book="x",
        rgb=rgb,
        rank=i,
        page=i,
        score=0.9 / i,
        comparison=dict(logits=[[v, 0], [0, v]], margin=v, page=rgb),
    )


def test_rank_allowance_alignment_and_ties():
    rows = [vote("a", 1, 0), vote("b", 2, log(2)), vote("c", 3, log(3) + 1)]
    got = cmp.ordered(rows)
    assert [x["first_rank"] for x in got] == [3, 1, 2]
    assert [x["rank"] for x in got] == [1, 2, 3]
    assert got[0]["score"] == pytest.approx(1)
    assert got[0]["search_score"] == 0.9 / 3
    assert rows[2]["rank"] == 3
    rows[2]["comparison"]["page"] = "a"
    with pytest.raises(ArithmeticError):
        cmp.ordered(rows)
    with pytest.raises(ValueError):
        cmp.ordered(rows[:1] * 2)
    with pytest.raises(ValueError):
        cmp.ordered([])


def test_real_pixel_address_and_preserved_pictured_query(monkeypatch):
    pics = [Image.new("RGB", (2, 3), (10 * i, 45, 5)) for i in range(7)]
    rgb = [cmp.pages.identity(x) for x in pics]
    query = NS(picture=pics[0], key=rgb[0])
    net = NS(eye=NS(question=lambda q: query), writer=True)
    volumes = {
        "x": NS(
            directory={"source_sha256": "s"},
            identities=rgb[1:],
            page=lambda i: NS(picture=pics[i + 1], key=rgb[i + 1]),
        )
    }
    calls = []

    def select(eye, question, book, method):
        assert eye is net.eye and book == "x" and method == "picture"
        ranking = NS(
            order=list(range(6)),
            question=rgb[0],
            entry=lambda i: dict(
                book=book, page=i + 1, rank=i + 1, score=0.5, rgb=rgb[i + 1]
            ),
        )
        return ranking, None

    library = NS(books=NS(encoder=True, select=select), volumes=volumes)

    def compare(app, page, q):
        assert app is net and q is pics[0]
        i = pics.index(page)
        calls.append(i)
        return dict(vote(rgb[i], i, float(i))["comparison"], question=rgb[0])

    monkeypatch.setattr(cmp.books, "load_pixel", lambda d, i: pics[i])
    monkeypatch.setattr(cmp.evidence, "vote", compare)
    page, citation = cmp.choose(net, library, "What?", "x")
    assert page is pics[5] and calls == [1, 2, 3, 4, 5]
    assert citation["rgb"] == rgb[5] and citation["rank"]["compared"] == 5
    assert citation["number"] == 5 and citation["count"] == 6
    volumes["x"].page = lambda i: NS(picture=pics[2], key=rgb[2])
    with pytest.raises(ArithmeticError):
        cmp.choose(net, library, "What?", "x")


def test_no_comparing_unrelated_scopes(monkeypatch):
    reader = Reader()
    monkeypatch.setattr(reader, "_turn", lambda request, pdf: request["scope"])
    req = dict(mode="wide", compare_pages=True, book="volume")
    assert reader.ask("year", **req) == dict(book="volume", compare=True)
    for change in (
        dict(mode="auto"),
        dict(book="*"),
        dict(book=None),
        dict(page=2),
        dict(spread=[1, 2]),
        dict(compare_pages=1),
    ):
        with pytest.raises(ValueError):
            reader.ask("year", **(req | change))
    active = room.Workspace(NS(writer=None, about={}))
    assert not active.features()["compare_pages"]
    for value in (False, 1, None, "yes", True):
        with pytest.raises(ValueError):
            active.fresh("year", mode="wide", selection=dict(book="x", compare=value))
