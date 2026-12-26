"""No publisher records or pretrained models."""

from types import SimpleNamespace
from itertools import product

from research.unseen_exams import reserve, recover


def test_occurrences_allow_the_second_match():
    for p, a, b in product(
        ("xy", "xyx", "xxxy", "yxxxyxx"), ("x", "xy", "xx", "y"), ("x", "xy", "xx", "y")
    ):
        if a in p and b in p:
            assert reserve.old.disjoint(
                reserve.locations(p, a), reserve.locations(p, b)
            ) == recover.separated(p, a, b)


def test_original_order_blocked_choices_and_shared_page(monkeypatch):
    p = "山路很长。上山看星星，下山看月亮。" + "一" * 48
    pairs = [
        ("以下哪个答案正确？", "山"),
        ("到了哪里？", "未提及"),
        ("之前的问题", "山"),
        ("上山看到了什么？", "星星"),
        ("能看到一颗什么？", "星"),
        ("下山看到了什么？", "月亮"),
    ]
    rows = [dict(answer=a, question=q) for q, a in pairs]
    source = [
        (str(i), "m", i, str(i), extra + p, rows) for i, extra in enumerate(["", "一"])
    ]
    gate = SimpleNamespace(overlaps=lambda x: False)
    samples, refs, counts = reserve.select(source, {"之前的问题"}, set(), gate)
    assert len(samples) == len(refs) == 1
    assert counts["documents"]["shared"] == 1
    assert [t["index"] for t in samples[0]["prompts"]] == [3, 5]
    assert all("answer" not in t for t in samples[0]["prompts"])
    assert [v[0]["text"] for v in refs[0]["gold"]] == ["星星", "月亮"]
    for t in samples[0]["prompts"]:
        assert t["hashes"] == recover.proofprint(p, t["question"])
    monkeypatch.setattr(
        recover.source, "corpus", lambda k: [] if k[0] == "d" else [([p], rows, "0")]
    )
    monkeypatch.setattr(recover, "fields", lambda: iter(["之前的问题"]))
    [check] = recover.recover(gate)
    assert [o[0] for o in check[-1]] == [3, 5]
    assert reserve.select(source, {"之前的问题"}, {"一" * 48}, gate)[0] == []
