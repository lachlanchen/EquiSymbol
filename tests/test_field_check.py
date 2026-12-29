"""Page blocks with two requests stay intact in both independent estimators."""

from collections import Counter
import pytest

from research.printed_fields import check, grade, control


def example(i, date):
    ok = i % 4 != 3
    methods = {
        k: dict(
            head=ok,
            page=ok,
            positioned=ok,
            label=ok,
            answer=ok,
            grounded=ok,
            box=0.6 if ok else 0.0,
            label_overlap=0.55 if ok else 0.0,
            exchanged=False,
            exchanged_grounded=False,
        )
        for k in grade.MODES
    }
    methods["book_edit"].update(head=False, answer=False, grounded=False)
    return dict(
        edition="ayto",
        task="date" if date else "entry",
        face="normal",
        page=1 + i // 2,
        cluster=i // 2,
        methods=methods,
        timings={"book": 0.1, "given": 0.01},
        training=i % 2 == 1,
        prior={
            k: dict(page=i % 2 == 1, top5=True, refused=False) for k in control.NAMES
        },
        writer=dict(answer=i in (0, 1), exchanged=False, seconds=0.9),
        request_readback=ok,
    )


@pytest.mark.parametrize("date", [True, False])
def test_whole_pages(date):
    rows = [example(i, date) for i in range(8)]
    panel = grade.dates(rows, "normal") if date else grade.entry(rows, "ayto", "normal")
    groups = [[2 * i, 2 * i + 1] for i in range(4)]
    tally = Counter()
    check.recount(panel, rows, groups, date, tally)
    assert tally["intervals"] >= 10
    if date:
        assert panel["pairs"]["book_agreement"]["answer"] == 2
        assert panel["gain"]["book_edit"]["difference"] == 0.5
    else:
        assert panel["gain"]["chain"]["difference"] == 0.25
    panel["gain"]["book_edit"]["lower"] += 0.2
    with pytest.raises(AssertionError):
        check.recount(panel, rows, groups, date, tally)


def test_independent_coordinates_need_correct_sheet():
    measurements = dict(
        page=4,
        word="a",
        code="17",
        box=[0.12, 0.2, 0.36, 0.4],
        tag=[0.33, 0.2, 0.5, 0.4],
    )
    on = dict(sheet=4, head=[1, 2, 4, 4], tag=[3, 2, 5, 4])
    answer = dict(
        entry=on,
        reading="a",
        packet="local",
        stop="complete",
        value="17",
        status="ready",
    )
    cells = [[0.0] * 12, [0.0] * 12]
    cells[0][1] = 1.0
    cells[1][7] = 1.0
    packet = {"local": dict(data=dict(tag=dict(cells=cells)))}
    for i in (4, 5):
        on["sheet"] = i
        fields = check.decode(answer, measurements, (10, 10), packet, True)
        assert fields["grounded"] == (i == 4)
        earlier = grade.native_stats(answer, measurements, (10, 10), True)
        assert all(fields[k] == earlier[k] for k in fields)
