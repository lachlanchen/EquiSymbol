from research.follow_ink.sources import (
    pair,
    address,
    partition,
    Registry,
    select,
    c,
    norm,
)


class Codec:
    @staticmethod
    def encode(x):
        return [1]


def article():
    p = "The train with the letter B leaves for Edinburgh before sunset. The train to London leaves in the morning."
    return dict(
        title="Timetable",
        paragraphs=[
            dict(
                context=p,
                qas=[
                    dict(
                        id=n,
                        question=q,
                        answers=[dict(text=a, answer_start=p.index(a))],
                    )
                    for n, q, a in (
                        ("f", "Which destination comes first?", "Edinburgh"),
                        ("g", "Where does the second train go?", "London"),
                    )
                ],
            )
        ],
    )


def test_strict_address_and_disjoint_meaning():
    assert (
        address("Apple apple", {"answers": [dict(text="apple", answer_start=0)]}) == []
    )
    assert address("沪", {"answers": [dict(text="沪", answer_start=0)]}) == [(0, 1)]
    assert (
        pair(
            "Alaska and alaska",
            [
                dict(id="s", ask="1", sites=[(0, 6)]),
                dict(id="t", ask="2", sites=[(11, 17)]),
            ],
        )
        is None
    )


def test_no_answers_in_sources():
    d = article()
    docs, _ = select([d], "en", False, Codec(), Registry(), 128)
    assert len(docs) == 1
    panel, gold = partition({"en": [*docs, dict(docs[0], key="other")]})
    assert len(panel) == len(gold) == 2 and "sites" not in str(panel)
    assert panel[0]["donor"] == "other" and panel[1]["donor"] == docs[0]["key"]
    for field, v in [
        ("pages", norm(docs[0]["page"])),
        ("questions", norm("Where does the second train go?")),
        ("ids", "g"),
    ]:
        assert not select(
            [d], "en", False, Codec(), Registry({field: [c.digest(v)]}), 128
        )[0]
