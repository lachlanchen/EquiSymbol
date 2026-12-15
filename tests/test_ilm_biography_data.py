"""Source-only fixtures. No pages or model inference."""

from types import SimpleNamespace
import fitz
import pytest
from research import ilm_biography_data as d


def row(title="Vale, Al(ex)", date=" (b. Nov. 12, 1905, A.)", rot=False):
    spans = []
    start = 0
    for text, style in [(title, d.STYLE), (date, "Times-Roman")]:
        chars = []
        for j, c in enumerate(text, start):
            x, y = j * 6, 21
            box = (x, y, x + 6, y + 10)
            if rot:
                box = (800 - x - 6, 600 - y - 10, 800 - x, 600 - y)
            chars.append(dict(c=c, bbox=box))
        start += len(text)
        spans.append(dict(font=style, color=0, chars=chars))
    matrix = fitz.Matrix(-1.0, 0.0, 0.0, -1.0, 800.0, 600.0) if rot else fitz.Matrix(1, 1)
    page = SimpleNamespace(rect=fitz.Rect(0, 0, 800, 600), number=5, rotation_matrix=matrix)
    return d.parse(dict(spans=spans), page, (8, 1))


def test_original_geometry():
    status, v = row()
    assert status == "admitted" and v["query"] == "Alex Vale"
    assert v["answer"] == "1905" and v["date_box"][2] - v["date_box"][0] == 48.0
    assert row(rot=True) == (status, v)
    assert row("Wei, Lan", " (b. 1804, ")[1]["query"] == "Lan Wei"
    assert row("Seal, B.", " (b. September 1860–d. ")[1]["answer"] == "1860"
    assert not set(
        d.project(
            dict(
                page=6,
                group="x",
                split="dev",
                entries=[dict(v, negative="u", negative_id="i", donor=None)],
            )
        )["cases"][0]
    ) & {"title", "answer", "line", "date_box"}


@pytest.mark.parametrize(
    "date",
    [
        " (b. c. 1612, England)",
        " (b. Nov. 165?,",
        " (b. 1822?–",
        " (b. 1763/4",
        " (b. 1222 or 1225",
        " (b. 999,",
        " November 1764",
        " (b. 2000-03",
        " (b. 1903 BC",
    ],
)
def test_ambiguous_year(date):
    assert row(date=date)[1] is None


def test_duplicate_direction_and_groups():
    rows = []
    for i, s in enumerate(
        ("Vale, Al", "Vale, Alice", "West, Bob", "North, Ada", "West, Bob", "Pine, Bea"), 1
    ):
        item = row(s)[1]
        rows.append(dict(item, leaf=i, id="item" + str(i)))
    g, split = d.group(rows)
    assert g[1] == g[2] and split[1] == split[2] and g[4] != g[5]
    assert d.group(rows[::-1]) == (g, split)
    study, rej = d.assign(rows, {i: "" for i in range(1, 7)})
    assert rej["ambiguous"] == 2
    for pages in study.values():
        for p in pages:
            for q in p["entries"]:
                assert q["full"] != "bobwest"
                assert g[q["negative_leaf"]] != p["group"] and split[q["negative_leaf"]] == p["split"]


def test_training_split_guard():
    with pytest.raises(ValueError):
        next(d.inputs(None, "dev", training=True))
