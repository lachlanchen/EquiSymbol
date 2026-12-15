"""Join the original question roster only after both visual releases are signed."""

from collections import Counter, defaultdict
from time import perf_counter
import sys

from research import read_ilm_library as logged, score_stream_written_illustrations as art
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

OLD = "5024af2f6ca2dc6ab6741e113d20e63a38ceba1e3f4d70225c3e300d73393eb4"
RESULT = logged.BASE / "result.json"
GRADES = logged.BASE / "grades.jsonl.gz"
SEED = 8125234
CODE = art.CODE + ("research/score_ilm_library.py",)


def controls(registry):
    if sha(art.RESULT) != OLD:
        raise ValueError("Use the original visual reports")
    signed = read(art.RESULT)
    raw, control = art.reader.authenticated(signed["interpreter"])
    assert control == registry
    supplied = {(x["example"], x["layout"]): x for x in load_rows(art.LEDGER, signed["ledger"])}
    assert len(supplied) == 4096
    old = art.previous()
    address, prior = logged.rend.authenticated("address", logged.ADDRESS)
    assert registry == prior
    a = list(logged.rend.responses("search", address, registry))
    b = list(art.reader.responses("search", raw, registry))
    c = {x["uid"]: x for x in art.reader.responses("illustrated", raw, registry)}
    assert len(a) == len(b) == 1024 and len(c) == 3072
    return old, supplied, a, b, c


def grades(pin):
    registry, saved, note = logged.verified(pin)
    old, supplied, a, b, c = controls(registry)
    _, asks, rows = art.plan.books.projections(art.plan.transfer.SHEETS)
    articles = {r["example"]: r for r in rows if r["layout"] == "intact"}
    assert len(articles) == 1024
    labels = art.former.sources()
    data = list(load_rows(logged.READ, note["readings"]))
    assert len(data) == 2048
    view = art.plan.Sources()
    for i, q in enumerate(asks):
        k = q["index"]
        lang = art.former.LANGUAGES[q["language"]]
        assert i == k * 4 + q["language"] * 2 + q["reverse"]
        label = labels[k]
        record = label[0]["record"]
        former = supplied[i, art.LOOKUP]
        initial = old[i, art.LOOKUP]
        assert initial["record"] == record
        assert former["language"] == lang and former["reverse"] == q["reverse"]
        scores = {"assistant": initial["grade"], "assistant_given": old[i, "intact"]["grade"]}
        results = {}
        for key, x in (
            ("address", a[i]),
            ("raw", b[i]),
            ("given", c[f"{i}/intact"]),
        ):
            consultation = key in ("address", "raw")
            assert x["uid"] == (str(i) if consultation else f"{i}/intact")
            ref = art.visit_info(x["visit"]) if consultation else None
            scores[key] = art.former.score("native", "intact", q, label, x["answer"], ref)
            results[key] = dict(
                stop=x["answer"]["stop"],
                hash=x["answer"]["hash"],
                status=x["visit"]["status"] if consultation else "given",
            )
        assert scores["raw"] == former["writer"] and scores["assistant"] == former["prior"]
        assert scores["given"] == supplied[i, "intact"]["writer"]
        assert scores["assistant_given"] == supplied[i, "intact"]["prior"]
        assert (
            former["hash"] == results["raw"]["hash"]
            and supplied[i, "intact"]["hash"] == results["given"]["hash"]
        )
        for offset, arm in enumerate(logged.emitted.ARMS):
            item = data[2 * i + offset]
            j = logged.emitted.donor(i, arm)
            assert (item["uid"], item["arm"], item["source_id"]) == (i, arm, j)
            assert q["language"] == asks[j]["language"] and q["reverse"] == asks[j]["reverse"]
            assert (q["index"] == asks[j]["index"]) == (arm == "selected")
            assert item["question"] == saved[i]["question"]
            current = dict(saved[j]["visit"], status=item["status"])
            ref = art.visit_info(current)
            for opt in ("reader", "unique"):
                answer = item[opt]
                key = arm if opt == "reader" else arm + "_unique"
                scores[key] = art.former.score("native", "intact", q, label, answer, ref)
                if item["status"] != "found":
                    assert not any(scores[key].values())
            if ref["record"] == record:
                v = view.recall(articles[i]["article"])
                assert (
                    item["article"] == v.fingerprint
                    and logged.emitted.located.restore(view.joint, saved[j]) == v
                )
            results[arm] = dict(
                stop=item["reader"]["stop"], hash=item["reader"]["hash"], status=item["status"]
            )
        yield dict(
            uid=i, family=k, language=lang, reverse=int(q["reverse"]), grades=scores, actual=results
        )


def stats(rows):
    tests = {}

    def hits(arm, key):
        return [x["grades"][arm][key] for x in rows]

    totals = {}
    for arm, v in rows[0]["grades"].items():
        g = {k: sum(map(int, hits(arm, k))) for k in v}
        families = defaultdict(list)
        for x in rows:
            families[x["family"]].append(x["grades"][arm]["main"])
        g.update(
            families_all=sum(all(x) for x in families.values()),
            families_any=sum(any(x) for x in families.values()),
        )
        if arm in rows[0]["actual"]:
            g["statuses"] = dict(Counter(x["actual"][arm]["status"] for x in rows))
            g["stops"] = dict(Counter(x["actual"][arm]["stop"] for x in rows))
        totals[arm] = g
    for other, measure in (
        ("address", "main"),
        ("exchanged", "literal"),
        ("assistant", "main"),
        ("raw", "main"),
        ("given", "main"),
        ("exchanged", "pictures"),
        ("address", "grounded"),
        ("assistant", "grounded"),
    ):
        key = measure + "_" + other
        metric = art.exams.interval(
            [r["family"] for r in rows],
            hits("selected", measure),
            hits(other, measure),
            seed=SEED,
            draws=10000,
        )
        for signal, side in (("first_gain", 1), ("first_loss", -1)):
            metric[signal] = next(
                (
                    r["uid"]
                    for r in rows
                    if int(r["grades"]["selected"][measure]) - int(r["grades"][other][measure]) == side
                ),
                None,
            )
        tests[key] = metric
    changes = Counter()
    for r in rows:
        a = r["actual"]["selected"]
        for key in ("exchanged", "given"):
            b = r["actual"][key]
            changes[key] += int((a["hash"], a["stop"]) != (b["hash"], b["stop"]))
    return dict(
        requests=len(rows),
        families=len(families),
        totals=totals,
        comparisons=tests,
        different_pixels_or_stop=changes,
    )


def summary(rows):
    assert len(rows) == 1024 and [x["uid"] for x in rows] == list(range(1024))
    full = stats(rows)
    metrics = {}
    checks = {"third": full["totals"]["selected"]["main"] * 3 >= 1024}
    for lang in art.former.LANGUAGES:
        subset = [x for x in rows if x["language"] == lang]
        s = stats(subset)
        assert len(subset) == 512 and s["families"] == 256
        metrics[lang] = s
        for key in ("main_address", "literal_exchanged", "main_assistant"):
            threshold = -0.02 if key == "main_assistant" else 0.0
            checks[lang + "_" + key] = s["comparisons"][key]["interval"][0] > threshold
    eligible = all(v for k, v in checks.items() if not k.endswith("assistant"))
    return dict(
        overall=full,
        language=metrics,
        checks=checks,
        eligible=eligible,
        replacement=all(checks.values()),
    )


def main(pin):
    start = perf_counter()
    root = cpu()
    if RESULT.exists() or GRADES.exists():
        raise FileExistsError(RESULT)
    rows = list(grades(pin))
    report = summary(rows)
    digest = save_rows(GRADES, rows)
    assert list(load_rows(GRADES, digest)) == rows
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 1800
    write(
        RESULT,
        dict(
            interpreter=pin,
            previous=OLD,
            previous_address=logged.ADDRESS,
            earlier=art.EARLIER,
            code={k: sha(k) for k in CODE},
            seed=SEED,
            draws=10000,
            **report,
            grades=digest,
            cost=cost,
        ),
    )
    print(sha(RESULT), report["checks"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
