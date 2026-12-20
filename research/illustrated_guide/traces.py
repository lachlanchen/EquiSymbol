"""Source-only replay of actual model paths and intervened first pictures."""

from collections import Counter
from zipfile import ZipFile
from equisymbol.visual_dialogue import (
    library,
    volume as v,
    columns,
    reattach as vis,
    illustration as form,
)
from research.visual_dialogue import common as c, responses as paths
from research.visual_library import ledger as old
from research.inline_glyphs import traces
from . import choose as d

HEAD = "head"
HOME = d.W / "replies"
FILES = old.FILES
FREE = (0, 1, 3, 4)
GIVEN = (2, 5)
VIEWS = ("actual", "supplied", "rotated", "displaced")
FEEDBACK = ("supplied", "displaced")


def locations(arm):
    if arm not in (HEAD, *vis.ARMS):
        raise ValueError(arm)
    return d.E / ("output_" + arm + ".json"), HOME / arm


def identity(r):
    return {k: r[k] for k in ("rank", "pool", "family", "title")}


def check_source(x):
    for i, q in enumerate(x["questions"]):
        assert (
            q["lang"] == ("en", "zh")[i // 3]
            and q["task"] == ("broad", "specific", "intervention")[i % 3]
        )
        old.picture(q)
        if i in GIVEN:
            assert len(set(q["supplied"])) == len(q["supplied"]) == 2 and set(
                q["supplied"]
            ).issubset(x["rows"])
    assert (
        len(x["questions"]) == 6
        and x["questions"][2]["supplied"] == x["questions"][5]["supplied"]
    )


def supplied(book, r):
    page = book.lookup(r["title"])
    assert page.group == r["family"]
    table, _ = v.table(book, page)
    assert [s.ink.digest for s in table.rows] == r["rows"]
    assert [d.history.photograph(a, "clear") for a in (table, table.rotated())] == r[
        "images"
    ]
    return table


def physical(table):
    image, boxes = table.render()
    layout = form.Layout.measure(image, boxes)
    assert len(layout.rows) == len(table.rows)
    for box, item in zip(boxes, table.rows, strict=True):
        if d.history.Glyph.from_image(image.crop(box)) != item.ink:
            raise ArithmeticError("Lost source shape")
    return image, layout


def real(book, titles):
    assert set(titles) == set(FREE)
    return {i: library.read_page(book, t) for i, t in titles.items()}


def supplied_ink(table, mark):
    (slot,) = [x for x in table.rows if x.ink.digest == mark]
    return slot.ink


def views(q):
    return (
        [(k, None) for k in VIEWS]
        if q["task"] != "intervention"
        else [(k, x) for k in FEEDBACK for x in q["supplied"]]
    )


def confirm(review, expected, mark):
    if mark is not None:
        if (
            not review.path
            or review.path[0].boundary != "picture"
            or len(review.path[0].surface) != 1
            or review.path[0].surface.cells[0].digest != mark
        ):
            raise ValueError("First injection changed")
    for s in review.path:
        if s.boundary == "picture":
            if len(s.surface) != 1:
                raise ValueError("Split drawing")
            address = expected.receive(s.surface.cells[0])
            assert expected.rows[address - 1].ink == s.surface.cells[0]


def inspect(arm, pin, bindings, spec, source, headings=None):
    path, folder = locations(arm)
    rec = c.read(path, pin)
    c.verify(rec["bindings"])
    assert (
        rec["bindings"] == bindings
        and rec["arm"] == arm
        and rec["gpu"]["base"] == spec["gpu"]["base"]
    )
    assert set(rec["files"]) == set(FILES)
    for k, h in rec["files"].items():
        c.check(folder / k, h)
    ledger = c.consume(folder / FILES[0], rec["files"][FILES[0]])
    costs = list(c.consume(folder / FILES[2], rec["files"][FILES[2]]))
    assert rec["seconds"] == traces.account(costs)
    seen = set()
    counts = Counter()
    out = []
    with ZipFile(folder / FILES[1]) as z, v.library() as book:
        for j, (x, t, stored) in enumerate(zip(source, costs, ledger, strict=True)):
            assert t["rank"] == x["rank"] and stored["source"] == identity(x)
            if arm == HEAD:
                check_source(x)
                decoded = {}
                for i, row in zip(FREE, stored["turns"], strict=True):
                    assert (
                        row["index"] == i
                        and row["question"] == x["questions"][i]["question"]
                        and row["title"]["limit"] == columns.MAX_TITLE
                    )
                    title = paths.replay(z, row["title"], seen)
                    _, status = library.read_page(book, title)
                    assert status == row["status"]
                    decoded[i] = title
                    counts.update([status, "requests"])
                out.append(decoded)
                continue
            actual = real(book, headings[j])
            supplied_table = supplied(book, x)
            moved = supplied_table.rotated()
            pairs = {
                "supplied": supplied_table,
                "displaced": supplied_table,
                "rotated": moved,
            }
            for i, (q, turn) in enumerate(
                zip(x["questions"], stored["turns"], strict=True)
            ):
                assert turn["question"] == q["question"] and i == turn["index"]
                counts["requests"] += 1
                chosen, status = actual.get(i, (None, None))
                assert turn["status"] == status
                complete = {}
                for (kind, mark), entry in zip(views(q), turn["views"], strict=True):
                    assert (kind, mark) == (entry["kind"], entry["forced"])
                    table = chosen if kind == "actual" else pairs[kind]
                    counts[kind] += 1
                    if table is None:
                        assert (
                            kind == "actual"
                            and entry["page"] is None
                            and entry["answer"] is None
                        )
                        counts["absent"] += 1
                        continue
                    assert entry["page"] == old.summary(table)
                    result = traces.replay(z, seen, entry["answer"], table)
                    confirm(result, table, mark)
                    counts["pictures"] += sum(
                        s.boundary == "picture" for s in result.path
                    )
                    counts["decisions"] += len(result.path)
                    counts[result.stop] += 1
                    complete[kind, mark] = entry
                if (
                    i in FREE
                    and chosen is not None
                    and old.summary(chosen) == old.summary(supplied_table)
                ):
                    assert (
                        complete["actual", None]["answer"]
                        == complete["supplied", None]["answer"]
                    )
                if arm == "address":
                    for mark in q.get("supplied", [None]):
                        assert (
                            complete["displaced", mark]["answer"]
                            == complete["supplied", mark]["answer"]
                        )
            out.append(stored)
        assert len(seen) == rec["packets"] == len(z.infolist()) and set(
            z.namelist()
        ) == {h + ".eqg" for h in seen}
    if rec["counts"] != counts:
        raise ArithmeticError((rec["counts"], counts))
    return out
