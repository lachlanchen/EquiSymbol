import pytest
from research.paired_fields import grade as g, metrics as m, messages as u


def entry(text):
    return dict(text=text, valid=True, stop="close")


def fixture():
    pair = dict(images=[dict(fields=["A", "C"]), dict(fields=["B", "D"])])
    gold = m.keys([[[s] for s in row["fields"]] for row in pair["images"]])
    records = []
    refs = {}
    replies = {a: [] for a in m.ARMS}
    for topic in ("form", "passage"):
        for i in range(4):
            for lang in ("en", "zh"):
                key = f"{topic}-{i}" + (lang if topic == "passage" else "")
                records.append(dict(key=key, topic=topic, lang=lang))
                refs[key, lang] = gold
                for k in m.ARMS:
                    for v in u.VIEWS:
                        message = v.target(pair)
                        if k == "public" or (k == "answer" and i != 0):
                            message = "\n".join(reversed(message.splitlines()))
                        replies[k].append(entry(message))
    return records, replies, refs


def test_complete_unit_requires_all_eight_or_sixteen():
    records, replies, refs = fixture()
    result = g.compare(records, replies, refs)
    table = m.measure(result)
    assert table["all_sixteen"] == {"public": 0, "answer": 1, "match": 4}
    assert table["form"]["answer"]["average"] == 0.25
    assert table["passage"]["match"]["average"] == 1.0
    assert m.choose(table)["selected"] == "match"
    replies["match"][5] = entry("")
    table = m.measure(g.compare(records, replies, refs))
    assert table["all_sixteen"]["match"] == 3
    assert table["form"]["match"]["average"] == 0.875
    assert table["detail"]["form/en"]["match"]["both"] == 31
    records[0]["key"] = records[2]["key"]
    with pytest.raises(ValueError):
        g.compare(records, replies, refs)


def test_freeze_failure_never_opens_labels(monkeypatch):
    def guard(pin):
        raise ValueError("no release")

    monkeypatch.setattr(g.closure, "authenticated", guard)
    for f in ("receipts", "articles"):
        monkeypatch.setattr(g, f, lambda bank: pytest.fail("annotations"))
    with pytest.raises(ValueError, match="no release"):
        g.gold("", "")
    monkeypatch.setattr(g.closure, "authenticated", lambda pin: (None, {}))
    monkeypatch.setattr(g.prior, "authenticated", guard)
    with pytest.raises(ValueError, match="no release"):
        g.gold("", "")


def test_only_one_corpus():
    rec, y, labels = fixture()
    y["match"][64:] = y["public"][64:]
    decision = m.choose(m.measure(g.compare(rec, y, labels)))
    assert decision["selected"] == "public" and decision["gates"]["match"]["form"]
    y["match"] = y["public"]
    assert m.choose(m.measure(g.compare(rec, y, labels)))["selected"] == "public"
