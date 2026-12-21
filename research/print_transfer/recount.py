"""Independent paired recount of four readings of each photograph.
Only aggregate comparisons of the two execution settings are released.
"""

from decimal import Decimal
from pathlib import Path
import re
import sys
import unicodedata
from collections import Counter

import numpy as np

from research.visual_dialogue import common as c


OLD = c.BASE / "print-reading"
DATA = c.HOME / "print-reading"
HERE = c.BASE / "print-transfer"
PRIVATE = c.HOME / "print-transfer" / "replies"
PLAN = "e479423605721228d1ce6def4aa7a90347c9343a68b405ee90bfe5dec1184180"
PREVIOUS = "4819039cff1bb609ffce0c5fe91dd0ba90d7f898b39bc890913da2dc63dd059a"
MODES = ("photo", "choice")
RULES = ("strict", "relaxed")
GRADE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
SCAN = re.compile(GRADE.pattern, re.ASCII)


def clean(raw):
    return unicodedata.normalize("NFKC", raw).replace("−", "-")


def grade(v, truth, science=False):
    if not v["valid"] or v["stop"] not in ("stop", "close") or not v["text"]:
        return False, False
    a = v["text"].strip()
    if not a:
        return False, False
    if science:
        return a == truth, bool(re.match(re.escape(truth) + r"(?=$|[^\w]|_)", a))
    last = clean(a.splitlines()[-1]).strip()
    value = Decimal(clean(str(truth)).replace(",", ""))

    def same(term):
        return (
            len(term) < 96
            and bool(GRADE.fullmatch(term))
            and Decimal(term.replace(",", "")) == value
        )

    nums = SCAN.findall(clean(a))
    return same(last), bool(nums) and same(nums[-1])


def summarize(h):
    # one strict or relaxed rule. Axes: item, reader, reading, printing.
    assert h.ndim == 4 and h.shape[1:] == (2, 2, 2) and h.dtype == bool
    paired = h.all(-1).astype(int)
    diff = paired[:, :, 1] - paired[:, :, 0]
    n = len(diff)
    sampling = np.random.default_rng(1200403).integers(n, size=(10000, n))

    def interval(x):
        return np.quantile(x[sampling].mean(-1), [0.025, 0.975]).tolist()

    table = np.zeros((3, 3), int)
    np.add.at(table, (diff[:, 0] + 1, diff[:, 1] + 1), 1)

    def summary(i):
        d = diff[:, i]
        return dict(
            photo=int(paired[:, i, 0].sum()),
            choice=int(paired[:, i, 1].sum()),
            gained=int((d == 1).sum()),
            lost=int((d == -1).sum()),
            delta=float(d.mean()),
            ci=interval(d),
        )

    interaction = diff[:, 1] - diff[:, 0]
    return dict(
        n=n,
        batched=summary(0),
        single=summary(1),
        change=float(interaction.mean()),
        interval=interval(interaction),
        joint=table.tolist(),
    )


def test_views(rows, results):
    called = 0
    for arm in MODES:
        packets = [p["turns"][arm] for p in rows]
        z = results["modes"][arm]
        assert z["steps"] == sum(len(a["record"]["feedback"]) for a in packets)
        assert z["n_positions"] == sum(a["position"] for a in packets)
        assert z["images"] == len(packets)
        assert z["seconds"] == sum(a["seconds"] for a in packets)
        assert z["route"] == Counter(a["plan"]["used"] for a in packets)
        assert z["stops"] == Counter(a["record"]["stop"] for a in packets)
        assert z["changed_visible"] == sum(
            a["packet"] != b["packet"]
            for a, b in zip(packets[::2], packets[1::2], strict=True)
        )
    for r in rows:
        turns = r["turns"]
        if turns["choice"]["plan"]["used"] == "photo":
            called += 1
            assert all(
                turns["photo"][k] == turns["choice"][k]
                for k in ("record", "position", "packet", "marks")
            )
    assert called == results["repeat"] == results["stable"]
    return called


def compare(group, rows, results, archive, gold):
    again = test_views(rows, results)
    assert len(rows) == 256
    assert [p["view"] for p in rows] == ["plain", "second"] * 128
    h = np.empty((256, 2, 2, 2), bool)
    codes = []
    for j, row in enumerate(rows):
        q = row["id"]
        if j % 2:
            assert q == codes[-1]
        else:
            codes.append(q)
        early = archive[(q, row["view"])]
        assert (
            row["group"] == early["group"] == group and row["frame"] == early["frame"]
        )
        assert early["decision"] == row["turns"]["choice"]["plan"]["selected"]
        for m, arm in enumerate(MODES):
            v = early["scores"][arm]
            h[j, 0, m] = (v["hit"], v["loose"])
            h[j, 1, m] = grade(row["turns"][arm]["record"], gold[q], group == "science")
    assert len(set(codes)) == len(codes)
    for m, arm in enumerate(MODES):
        primary = h[:, 1, m, 0].reshape(-1, 2)
        z = results["modes"][arm]
        assert primary.sum(0).tolist() == [z["plain"], z["second"]]
        assert (primary.sum(1) == 1).sum() == z["changed_grade"]
    out = {
        rule: summarize(h[:, :, :, k].reshape(-1, 2, 2, 2).transpose(0, 2, 3, 1))
        for k, rule in enumerate(RULES)
    }
    checked = out["strict"]["single"]
    assert (
        checked["ci"] == results["interval"]
        and checked["delta"] == results["difference"]
    )
    assert (
        checked["gained"] == results["gains"] and checked["lost"] == results["losses"]
    )
    assert all(checked[k] == results["modes"][k]["both"] for k in MODES)
    return out | dict(repeated=again)


def run(issued, score):
    tick = c.start()
    location = HERE / "recount.json"
    if location.exists():
        raise FileExistsError(location)
    c.check(HERE / "recount.md", PLAN)
    primary = c.read(HERE / "result.json", score)
    assert primary["source"] == issued
    new = c.read(HERE / "answers.json", issued)
    assert new["calls"] == 1536
    c.verify(new["bindings"])
    panel = c.read(OLD / "selection.json", new["panels"])
    previous = c.read(OLD / "result.json", PREVIOUS)
    answers = list(
        c.consume(PRIVATE / "answers.jsonl.gz", new["files"]["answers.jsonl.gz"])
    )
    assert len(answers) == 768
    key = {
        r["id"]: r["answer"]
        for r in c.consume(DATA / "test.keys.jsonl.gz", panel["keys"]["test"])
    }
    earlier = {
        (r["id"], r["view"]): r
        for r in c.consume(DATA / "outcomes.jsonl.gz", previous["scores"])
    }
    assert len(earlier) == previous["n"]
    groups = {
        g: compare(
            g,
            [r for r in answers if r["group"] == g],
            primary["groups"][g],
            earlier,
            key,
        )
        for g in ("en", "zh", "science")
    }
    maths = all(groups[g]["strict"]["single"]["ci"][0] > 0 for g in ("en", "zh"))
    assert primary["qualifies"] == dict(
        photo_repeat=True,
        arithmetic=maths,
        three_groups=maths and groups["science"]["strict"]["single"]["delta"] >= -0.02,
    )
    hashes = c.pins(
        [
            Path(__file__).relative_to(Path.cwd()),
            HERE / "answers.json",
            HERE / "result.json",
            OLD / "result.json",
            HERE / "recount.md",
            OLD / "selection.json",
        ]
    )
    print(
        c.save(
            location,
            dict(
                bindings=hashes,
                groups=groups,
                axes="Rows batched, columns single. In each axis loss, unchanged, gain.",
                cost=c.cost(tick),
            ),
        )
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
