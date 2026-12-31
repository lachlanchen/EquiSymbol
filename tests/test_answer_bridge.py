"""Physical answer composition must not leak either annotated answer to a prompt."""

from research.answer_bridge import population as data


def row(i):
    return dict(
        id=str(i),
        ids=[2 * i, 2 * i + 1],
        first=f"topic {i}",
        second=f"page {i}",
        whole=f"unassisted {i}?",
        prompt=f"first {i}?",
        slot="when was #1 born?",
        entity=f"E{i}",
        final=f"F{i}",
    )


def test_shared_receiver():
    duo = (row(1), row(2))
    a, b = (data.request(duo, i) for i in range(2))
    assert a["second"] == b["second"] == "page 1 page 2"
    assert a["together"] == "topic 1 page 1 page 2"
    assert a["prefix"] == "when was " and a["suffix"] == " born?"
    for r in duo:
        r.update(entity="DIFFERENT", final="another", aliases=["hint"])
    assert [a, b] == [data.request(duo, i) for i in range(2)]


def test_unique_across_roles():
    a, b, c, d = map(row, range(4))
    c["second"] = " TOPIC 0."
    d["ids"][0] = b["ids"][1]
    assert list(data.unique([a, b, c, d])) == [a, b]


def test_pairing_and_width():
    a, b, c, d = map(row, range(4))
    b["final"] = a["final"]
    assert list(data.pairs([a, b, c, d], True)) == [[a, c], [b, d]]
    assert list(data.pairs([a, b, c, d], False)) == [[a, b], [c, d]]
    c["second"] = "See F0."
    assert not data.compatible(a, c, True) and data.compatible(a, c, False)
    c["second"] = "x" * (4096 - 2 - len(a["first"]) - len(a["second"]))
    assert data.compatible(a, c, False)
    c["second"] += "x"
    assert not data.compatible(a, c, False)
