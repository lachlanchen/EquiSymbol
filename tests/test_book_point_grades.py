import numpy as np
from research.grade_book_point import (
    ARMS,
    matches,
    ceiling,
    cells_visible,
    page_measures,
    aggregate,
    compare_panel,
)


def test_boundaries():
    x = (0, 0, 10, 8)
    assert matches(x, (0, 0, 20, 8))
    assert not matches(x, (0, 0, 20.01, 8))
    assert matches(x, (0, -8, 10, 8))
    assert not matches(x, (0, 0, 10, 16))
    assert not cells_visible([[5, 0, 15, 8]], [x])
    assert cells_visible([[5, 0, 15, 8]], [x, [10, 0, 15, 8]])


def test_cyclic_grade():
    boxes = np.array([[10 * x, 0, 10 * (x + 1), 8] for x in range(8)])
    lines = np.arange(8) // 4
    entries = []
    output = []
    for i, word in enumerate(("x", "y")):
        head, date = boxes[4 * i], boxes[4 * i + 1]
        entries.append(
            dict(
                id=word,
                next="xy"[1 - i],
                date=str(i),
                heading_box=head,
                date_box=date,
                heading_cells=[head],
                date_cells=[date],
            )
        )
        for face in ("ordinary", "serif"):
            for present in (True, False):
                modes = {}
                for method in ARMS:
                    active = present and "blind" not in method
                    modes[method] = dict(
                        parts=[
                            dict(box=v.tolist(), start=4 * i + k, width=1) if active else None
                            for k, v in enumerate((head, date))
                        ]
                    )
                output.append(dict(id=word, positive=present, face=face, visual="fixture", arms=modes))
    assert all(x["joint"] == 1 for x in ceiling((boxes, lines), entries))
    case = dict(part="test", pdf_page=1, entries=entries)
    samples = {}
    progress = list(page_measures(case, (boxes, lines), output, samples))
    stats = compare_panel([aggregate(progress[:2])])
    assert stats["paired"]["predict/predict-blind"]["joint"] == dict(lo=1.0, hi=1.0, mean=1.0)
    w = stats["methods"]["predict"]
    assert (
        w["joint"]["hits"]
        == w["switched"]["hits"]
        == w["exchange_pair"]["hits"]
        == w["negative"]["hits"]
        == 2
    )
    assert w["exchange_wrong"]["hits"] == 0
    assert len(samples) == 1 and samples["success"]["id"] == "x"


def test_independent_projection_and_intervals():
    from research.recount_book_point import panel_checks, limits
    from research.grade_book_point import METRICS

    boxes = np.array(
        [[10 * x, 0, 10 * (x + 1), 8] for x in range(64)]
        + [[10 * x, 20, 10 * (x + 1), 28] for x in range(64)]
    )
    lines = np.arange(128) // 64
    targets = [
        dict(heading_box=[x, 0.5, x + 26, 7.5], date_box=[x, 19.0, x + 9, 29.0])
        for x in range(-15, 655, 27)
    ]
    assert ceiling((boxes, lines), targets) == [limits(boxes, lines, q) for q in targets]
    records = [
        dict(
            n=i + 1,
            grades={arm: {key: (i + j) % (i + 2) for key in METRICS} for j, arm in enumerate(ARMS)},
            paired=i,
            possible={"joint": i},
        )
        for i in range(5)
    ]
    count, error = panel_checks(compare_panel(records), records)
    assert count == 40 and error < 1.0e-13
