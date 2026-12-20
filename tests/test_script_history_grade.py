from copy import deepcopy
import pytest
from research.script_history import grade as g, pages as p


def record(number):
    title = "水"
    rank = str(number)
    original = ["source1", "source2", "source3"]
    table = dict.fromkeys(p.VIEWS, original)
    table.update(shorter=original[::2], empty=[])
    row = dict(title=title, rank=rank, images={"clear": "visible"}, questions=[])
    secret = dict(counts=3, originals=table)
    answer = dict(turns=[])
    for j in range(4):
        row["questions"].append(
            dict(
                text=p.ask(title, rank, g.former.KEYS[j // 2], bool(j % 2), True),
                question=j,
            )
        )
        views = {}
        for name in g.log.VIEWS:
            reply = table["clear" if name == "actual" else name]
            views[name] = dict(
                input={"rgb": "visible"},
                answer=dict(marks=reply[::-1] if j % 2 else reply[:], stop="stop"),
            )
        answer["turns"].append(
            dict(
                question=j,
                title={"record": dict(valid=True, text=title)},
                status="opened",
                views=views,
            )
        )
    return row, secret, answer


def test_exact_order_and_stop():
    row, key, answers = record(0)
    good = g.family(row, key, answers)
    assert all(good["paired"]["zh"].values()) and all(good["paired"]["en"].values())
    bad = deepcopy(answers)
    bad["turns"][0]["views"]["clear"]["answer"]["marks"].reverse()
    bad["turns"][3]["views"]["empty"]["answer"]["stop"] = "cap"
    bad["turns"][2]["title"]["record"]["text"] = "木"
    wrong = g.family(row, key, bad)
    assert wrong["paired"]["en"]["actual"] and not wrong["paired"]["zh"]["actual"]
    assert not wrong["paired"]["en"]["joint"] and not wrong["paired"]["zh"]["joint"]
    assert wrong["paired"]["zh"]["shorter"]
    totals = g.summary([good, wrong])
    assert totals["views"]["empty"]["blank"] == 7
    assert totals["views"]["actual"]["rate"] == 0.75
    bad["turns"][1]["views"]["actual"]["input"]["rgb"] = "OTHER"
    with pytest.raises(ValueError):
        g.family(row, key, bad)


def test_paired_and_no_default_from_reused_episodes():
    samples = [g.family(*record(i)) for i in range(64)]
    groups = {name: deepcopy(samples) for name in g.log.ARMS}
    for name in groups:
        for item in groups[name]:
            for v in item["paired"].values():
                if name == "original":
                    v.update({k: False for k in g.log.VIEWS}, joint=False)
                if name == "whole":
                    v["joint"] = False
                if name == "remove":
                    v["blind"] = False
    study = g.pool(groups)
    allscores = dict.fromkeys(("new", "sign", "word"), study)
    assert g.decision(allscores)["removal"]
    groups["whole"][1]["rank"] = "bad"
    with pytest.raises(ValueError):
        g.pool(groups)
    allscores["new"] = {"n": 0}
    assert not g.decision(allscores)["passed"]
