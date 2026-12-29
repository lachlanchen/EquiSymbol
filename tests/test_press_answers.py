from research.press_test import grade as g, review as r, reserve as v, study as s


def test_repetition_order_duplicates_and_edges():
    areas = [
        (1, 3, 21, 29),
        (21, 3, 37, 29),
        (37, 3, 47, 29),
        (1, 35, 22, 61),
        (22, 35, 44, 61),
    ]
    boxes = [
        (10, 5, 32, 14),
        (10, 28, 20, 38),
        (18, 40, 22, 46),
        (18, 40, 22, 46),
        (35, 41, 53, 44),
    ]
    assert g.mapping(boxes, areas) == [1, -1, 3, 3, -1]
    assert list(map(r.Page(areas), boxes)) == g.mapping(boxes, areas)


def test_two_traversals_distinguish_first_and_other_copies():
    line = "甲乙乙甲 乙"
    row = dict(id=7, question="哪兩個字？", answers=[dict(text="甲乙", answer_start=0)])
    detail = v.question(line, row, s.normalize, set())
    cells = [(i * 20, 0, (i + 1) * 20, 32) for i in range(len(line))]
    loc = r.Page(cells)
    for take, score, first in (
        ((0, 1), 1, 1),
        ((0, 2), 0, 0),
        ((3, 4, 5), 1, 0),
        ((0, 0, 1), 0, 0),
        ((1, 0), 0, 0),
    ):
        selected = [cells[i] for i in take]
        result = dict(
            route="transfer",
            form="serif",
            complete=True,
            source=selected,
            interval=[0, len(selected)],
            boxes=selected,
            status="complete",
            stop="complete",
            seconds=0,
            frame=0,
            text=None,
        )
        primary = g.gloss(line, cells, detail, result)
        alt = r.inspect(row, result, line, loc, [0, 2])
        assert (primary["hit"], primary["first"]) == alt[:2] == (score, first)
        assert primary["ordered"] == alt[2]


def test_cap_cannot_receive_a_correct_answer():
    q = dict(span=(0, 2), sites=[(0, 2)], strings=["甲乙"])
    result = dict(
        route="ink",
        complete=False,
        status="unfinished",
        stop="cap",
        frame=0.2,
        seconds=1,
        text="甲乙",
    )
    info = g.gloss("甲乙丙", [], q, result)
    assert (
        info["transcription"] == info["ordered"] == 1
        and info["hit"] == info["first"] == 0
    )


def test_pairing_and_missed_sites():
    def obs(h, k):
        return [
            dict(
                article=i,
                question=j,
                complete=1,
                transcription=0,
                literal=0,
                ordered=0.0,
                units=0,
                valid=1,
                unmapped=0,
                duplicates=0,
                present=k,
                first_marks=2,
                support=int(k == 2),
                visible=3,
                cells=4,
                seconds=1,
                frame=0.1,
                stop="interval",
                hit=p,
                first=p,
            )
            for i, mode in enumerate(h)
            for j, p in enumerate(mode)
        ]

    a = obs([[1, 1], [0, 0], [1, 0], [1, 1]], 2)
    b = obs([[1, 0], [0, 1], [0, 0], [1, 1]], 2)
    c = obs([[1, 0], [0, 0], [0, 0], [0, 0]], 1)
    cases = dict(zip(("transfer/typed", "transfer/serif", "transfer/jpeg"), (a, b, c)))
    totals = {k: g.public(v) for k, v in cases.items()}
    assert totals["transfer/typed"]["hit_pairs"] == 2
    assert g.direction(totals) == dict(
        native="transfer",
        language=False,
        alignment=True,
        images=dict(serif=dict(localize=True), jpeg=dict(localize=True)),
    )
    delta = g.compare(cases)["transfer/serif - transfer/typed"]
    assert (delta["losses"], delta["gains"], delta["mean"]) == (1, 0, -0.25)
