from research.illustrated_order import grade as g


def answers(*, left=False, reject=False, wrong=False):
    headings = dict(title=dict(record=dict(text="A", valid=True)), status="opened")
    row = dict(
        title="A", rank="aa", pool="sign", images=dict(clear="page"), questions=[]
    )
    earlier = dict(turns=[])
    actual = dict(source=dict(rank="aa"), turns=[])
    ref = dict(counts=3, originals={k: ["a", "b", "c"] for k in g.d.pages.VIEWS})
    ref["originals"]["shorter"] = ["a", "c"]
    ref["originals"]["empty"] = []
    for j in range(4):
        row["questions"].append(dict(question=j))
        prior = dict(**headings, question=j, views={})
        current = dict(
            question=j,
            delegate=reject,
            explicit=dict(
                photo=dict(title=("B" if wrong else "A"), reverse=j % 2),
                state="opened",
                page="page",
            ),
            conditional={},
        )
        for name in g.records.VIEWS:
            target = ref["originals"]["clear" if name == "actual" else name]
            goal = target if not j % 2 else target[::-1]
            original = dict(marks=target, stop="stop", packet="earlier")
            response = dict(
                marks=target if left else goal, stop="stop", packet="current"
            )
            prior["views"][name] = dict(answer=original)
            current["conditional"][name] = dict(selected=response, permuted=response)
            if name == "actual":
                current["actual"] = dict(answer=response)
        actual["turns"].append(current)
        earlier["turns"].append(prior)
    row.update(family="a", ordinal=0)
    actual["source"] = g.records.identity(row)
    return row, ref, actual, earlier


def score(**options):
    r, key, answer, e = answers(**options)
    rows = [g.family("fresh", r, key, answer, e, e)]
    return g.totals(rows)


def test_primary_decision_counts():
    z = score()
    x = z["methods"]
    assert x["previous"]["actual"]["pair"] == 0
    assert x["reordered"]["actual"]["pair"] == 2
    assert x["cpu"]["actual"]["pair"] == 2
    assert x["cpu"]["empty"]["empty"] == 4
    assert z["contrasts"]["cpu"]["actual"]["lo"] == 1.0
    assert z["captions"]["cpu"]["lo"] == 0
    keys = g.decision(
        dict(fresh=z, word=dict(paired=dict(lo=0.0)), sign=dict(paired=dict(lo=0.0)))
    )
    assert not keys["passed"]


def test_conditioning_is_separate():
    m = score(reject=True)["methods"]
    assert m["explicit"]["actual"]["pair"] == 2
    assert m["cpu"]["actual"]["pair"] == 0
    assert m["automatic"]["actual"]["pair"] == 0
    m = score(wrong=True)["methods"]
    assert m["selected"]["actual"]["pair"] == 2 and m["cpu"]["actual"]["pair"] == 0
    assert m["cpu"]["move"]["pair"] == 0
    m = score(left=True)["methods"]
    assert m["selected"]["actual"]["pair"] == 0 and m["selected"]["actual"]["bag"] == 4


def test_retention():
    r, key, answer, e = answers(reject=True)
    key["questions"] = [
        dict(zh=i // 2, variant=i % 2, marks=["a", "b", "c"]) for i in range(4)
    ]
    row = g.family("prior", r, key, answer, e, None)
    x = g.totals([row], True)
    assert (
        x["paired"]["lo"] == x["paired"]["hi"] == 0
        and x["methods"]["automatic"]["actual"]["pair"] == 2
    )
