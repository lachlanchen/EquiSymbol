"""Recount voluntary four-way answers using only publisher records and stored replies."""

from collections import defaultdict
from decimal import Decimal
import json
import re
import sys
import unicodedata
import numpy as np
import pyarrow.parquet as pq
from research.visual_dialogue import common as c

E, W = c.BASE / "parallel-reading", c.HOME / "parallel-reading"
ARMS = ("predict", "regular", "fork")


def decimal(text):
    if re.fullmatch(r"[-+]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", text):
        return Decimal(text.replace(",", ""))
    return None


def clean(text):
    return unicodedata.normalize("NFKC", str(text)).replace("−", "-").strip()


def gold():
    folder = W / "data"
    book = pq.read_table(folder / "openbook.parquet", use_threads=False)
    for i, obj in enumerate(book.to_pylist()):
        label = obj["answerKey"]
        pos = obj["choices"]["label"].index(label)
        yield f"book/{i}", (label, obj["choices"]["text"][pos])
    group = {}
    for setname, filename in (("math", "math.jsonl"), ("noise", "distractor.jsonl")):
        for i, line in enumerate((folder / filename).read_text().splitlines()):
            record = json.loads(line, parse_float=Decimal)
            ref = decimal(
                clean(
                    next(
                        record[k] for k in ("golden", "answer", "target") if k in record
                    )
                )
            )
            yield f"{setname}/{i}", ref
            if setname == "noise":
                key = record["original"]
                if key in group:
                    assert group[key] == ref
                group[key] = ref
    for j, v in enumerate(group.values()):
        yield f"original/{j}", v


def passed(raw, answer, step):
    if (
        not raw["valid"]
        or raw["stop"] not in {"stop", "close"}
        or raw["text"] is None
        or answer is None
    ):
        return False
    if isinstance(answer, tuple):

        def letters(t):
            return " ".join(unicodedata.normalize("NFKC", t).split())

        label, content = answer
        reply = letters(raw["text"])
        return reply[:1].upper() == label and reply[1:] == (
            "" if step == "short" else ". " + letters(content)
        )
    lines = clean(raw["text"]).splitlines()
    if not lines or decimal(lines[-1].strip()) != answer:
        return False
    work = set("".join(lines[:-1]))
    if step == "short":
        return len(lines) == 1
    return bool(work.intersection("0123456789") and work.intersection("+-*/=×÷"))


def evaluate(pin):
    start = c.start()
    rec = c.read(E / "result.json", pin)
    lock = c.read(E / "freeze.json", rec["freeze"])
    for v in (rec, lock):
        c.verify(v["bindings"])
    answers = dict(gold())
    assert len(answers) == 1520
    scored = list(
        c.consume(W / "scores/questions.jsonl.gz", rec["ledgers"]["questions"])
    )
    assert [x["id"] for x in scored] == list(answers)[:1100] + [
        f"original/{j}" for j in range(60)
    ] + [f"noise/{j}" for j in range(360)]
    values = {r["id"]: r for r in scored}
    assert set(answers) == set(values)
    scans = {}
    for arm in ARMS:
        home = "replies/questions/" + arm
        record = c.read(E / (home + ".json"), lock["releases"]["questions"][arm])
        name = "responses.jsonl.gz"
        seen = set()
        for row in c.consume(W / home / name, record["files"][name]):
            key = row["parent"]
            tag = row["form"] + "/" + row["view"]
            assert (key, tag) not in seen
            observed = row["record"]
            checks = values[key]["scores"][arm][tag]
            assert observed["visible"] == checks["paired_text"]
            assert passed(observed, answers[key], row["form"]) == checks["exact"]
            seen.add((key, tag))
        assert len(seen) == 6080
        scans[arm] = len(seen)

    intervals = 0
    stats = {}
    for part, grp in rec["primary"]["collections"].items():
        rows = [x for x in scored if x["part"] == part]
        block = grp["all"]
        assert len(rows) == block["n"]
        stats[part] = dict(
            n=len(rows), ungradable=sum(answers[x["id"]] is None for x in rows)
        )
        assert (
            len(rows) - stats[part]["ungradable"]
            == block["routes"]["predict"]["short/typed"]["gradable"]
        )
        families = defaultdict(list)
        for x in rows:
            families[x["family"]].append(
                [int(all(y["exact"] for y in x["scores"][a].values())) for a in ARMS]
            )
        stats[part]["exact"] = {
            arm: int(sum(np.sum(z, axis=0)[j] for z in families.values()))
            for j, arm in enumerate(ARMS)
        }
        assert all(
            n == block["joint"][k]["exact"] for k, n in stats[part]["exact"].items()
        )
        data = np.array([np.mean(z, axis=0) for z in families.values()])
        for key, contrast in block["paired"].items():
            i, j = map(ARMS.index, key.split("-"))
            delta = data[:, i] - data[:, j]
            n = len(delta)
            gen = np.random.default_rng(1200383)
            boot = gen.choice(delta, size=(10000, n)).mean(1)
            assert (
                int((delta > 0).sum()) == contrast["positive"]
                and int((delta < 0).sum()) == contrast["negative"]
            )
            np.testing.assert_allclose(
                np.percentile(boot, [2.5, 97.5]), contrast["ci95"], rtol=0, atol=1e-13
            )
            intervals += 1
    # Verify the decision on the full earlier panels from anchored per-item grades.
    earlier = {}
    for file in ("everyday", "pages"):
        earlier[file] = list(
            c.consume(W / ("scores/" + file + ".jsonl.gz"), rec["ledgers"][file])
        )
    totals = defaultdict(dict)
    for arm in ARMS:
        total = totals[arm]
        for task in ("mgsm", "arc", "ifeval"):
            for view in ("typed", "picture"):
                total[task + "/" + view] = np.mean(
                    [
                        x["scores"][arm][view]["hit"]
                        for x in earlier["everyday"]
                        if x["task"] == task
                    ]
                )
        for name in ("book", "reading", "wmt22/en-zh", "wmt22/zh-en"):
            key = name.split("/")[0]
            rows = [
                x
                for x in earlier["pages"]
                if x["task"] == key and (key != "wmt22" or x["subset"] == name[6:])
            ]
            for view in ("typed", "photograph"):
                filtered = [x for x in rows if view in x["scores"][arm]]
                if not filtered:
                    continue
                if key == "wmt22":
                    result = np.mean(
                        [x["scores"][arm][view]["score"] for x in filtered]
                    )
                else:
                    errors = {
                        x["family"]
                        for x in filtered
                        if not x["scores"][arm][view]["exact"]
                    }
                    n = len(set(x["family"] for x in filtered))
                    assert n * 2 == len(filtered)
                    result = 1 - len(errors) / n
                total[name + "/" + view] = result
        if arm != "predict":
            diff = {k: x - totals["predict"][k] for k, x in total.items()}
            check = rec["retention"]["checks"][arm]
            assert diff.keys() == check["delta"].keys()
            assert max(abs(x - check["delta"][k]) for k, x in diff.items()) < 1e-11
            assert {k for k, x in diff.items() if x < -0.02 - 1e-12} == set(
                check["losses"]
            )
    report = dict(
        source=c.sha(__file__),
        score=pin,
        arms=scans,
        primary=stats,
        all_intervals=intervals,
        retention_counts={k: len(v) for k, v in earlier.items()},
        differences=2 * len(totals["predict"]),
        cost=c.cost(start),
    )
    print(c.save(E / "recount.json", report), report["primary"])


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
