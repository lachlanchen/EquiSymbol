"""Join the sealed batch to its specialist and the original labels per item."""

from collections import defaultdict

from research.answer_runs import grade as aa
from research.phrase_ink import grade as tt
from research.written_numbers import grade as dd, check as independent
from . import study as s, emit, retention as r
from .emit import a, t, d

READING = "7504a82530de077e04b72949387aa7f15badc3e2b80a6f91e3f48b8d17a5cc4a"
TRANSLATION = "c2c07a48c02abd9e0548eb4ddabc7f52fef014596d78c92559110e5620c8e319"
LEDGER = "matched.gz"
CODE = [
    s.R / "ledger.py",
    s.R / "retention.py",
    *aa.CODES,
    *dd.CODE,
    t.s.R / "grade.py",
    t.s.old.R / "grade.py",
    t.s.initial.R / "grade.py",
    d.s.R / "check.py",
    "tests/test_course_retention.py",
]


def reading(doc):
    sealed = a.s.read("score", READING)
    old = a.s.read("outputs", sealed["outputs"])
    assert old["camera"] == emit.CAMERA and sealed["pick"] == aa.PICK == "trained_page"
    x = a.s.xq.read("reservation", a.s.IDENTITY["xquad"])
    xl = {m["group"]: m["en"]["answers"] for m in a.s.xq.rows(x, aa.extra.REFERENCES)}
    assert len(xl) == 48
    gold = (*aa.earlier.goal(), xl)
    seq = zip(
        a.s.rows(sealed, aa.DETAIL),
        a.s.rows(old, a.BOOK),
        s.rows(doc, emit.A + ".gz"),
        strict=True,
    )
    for i, (entry, raw, row) in enumerate(seq):
        assert entry["index"] == raw["index"] == row["index"] == i
        assert all(raw[k] == v for k, v in row.items() if k != "answer")
        obj = row["case"]
        name = aa.panel_id(obj)
        yes, ref = aa.gold_of(obj, gold)
        assert name == entry["panel"] and yes == entry["positive"]
        if name in r.SUPPORT:
            name += "/positive" if yes else "/negative"

        def calculate(answer):
            return aa.grade_line(answer, ref, yes, obj["lang"], aa.PICK)

        prior = calculate(raw["arms"].get(aa.PICK))
        assert prior == entry["stats"][aa.PICK]
        yield dict(
            task=emit.A,
            key=name,
            position=i,
            group=entry["group"],
            pair=entry["pair"],
            metric="ok",
            independent=prior,
            shared=calculate(row["answer"]),
        )
    assert i + 1 == 1910


def translated(doc):
    sealed = t.s.read("score", TRANSLATION)
    old = t.s.read("outputs", sealed["outputs"])
    assert sealed["method"] == old["method"] == emit.T_MODE
    _, cases, keys, addresses = t.questions()
    by = {(x["panel"], x["id"], x["view"]): x["location"] for x in addresses}
    assert len(by) == len(addresses)
    proposals = []
    for i, (key, prior, shared) in enumerate(
        zip(keys, t.s.rows(old, t.ROWS), s.rows(doc, emit.T + ".gz"), strict=True)
    ):
        assert (
            i == prior["index"] == shared["index"]
            and list(key) == prior["runs"] == shared["runs"]
        )
        proposals.append((prior["answers"][emit.T_MODE], shared["answer"]))
    records = tt.prior.material(t.s.prior("reservation"), cases)
    history = t.s.rows(sealed, tt.FILE)
    for i, (v, early) in enumerate(zip(records, history, strict=True)):
        assert all(early[k] == v[k] for k in ("panel", "group", "domain", "fresh"))
        assert [list(w) for w in v["windows"]] == early["windows"]
        for view in tt.VIEWS:

            def display(which):
                responses = []
                for place in v["windows"]:
                    j = by[place + (view,)]
                    responses.append(
                        tt.join_line(place, None if j is None else proposals[j][which])
                    )
                return tt.details(v, responses, v["reference"], v["source"])

            prior = display(0)
            assert all(
                early["methods"][emit.T_MODE][view][k] == v for k, v in prior.items()
            )
            yield dict(
                task=emit.T,
                key=v["panel"] + "/" + view,
                position=i,
                group=v["group"],
                eligible=early["eligible"],
                metric="order",
                independent=prior,
                shared=display(1),
            )
    assert i + 1 == 459


def calculated(doc, pin):
    sealed = d.s.read("result", pin)
    verified = d.s.read("reopen", sealed["reopen"])
    old = d.s.read("emit", verified["emit"])
    panel = d.s.read("panel", old["panel"])
    questions = {v["key"]: v for v in d.s.rows(panel, dd.panel.QUESTIONS)}
    labels = {v["key"]: v["answer"] for v in d.s.rows(panel, dd.panel.LABELS)}
    assert len(labels) == 900 and labels.keys() == questions.keys()
    trials = {
        (v["key"], v["view"]): v
        for v in d.s.rows(old, d.REPLIES)
        if v["model"] == "trained"
    }
    truth = {
        (v["key"], v["view"], v["arm"]): v
        for v in d.s.rows(sealed, dd.RESULTS)
        if v["arm"].startswith("trained_")
    }
    assert len(trials) == 1800 and len(truth) == 3600
    for i, row in enumerate(s.rows(doc, emit.D + ".gz")):
        uid, view = row["key"], row["view"]
        first = trials.pop((uid, view))
        assert all(first[k] == v for k, v in row.items() if k != "answers")
        q = questions[uid]
        for mode in d.MODES:
            early = truth.pop((uid, view, "trained_" + mode))

            def grade(x):
                raw = dd.math.grade(x["answers"].get(mode), mode, labels[uid])
                assert raw == independent.audit(
                    x, mode, independent.literal(labels[uid])
                )
                return raw

            prior = grade(first)
            assert prior == early["trial"] and all(
                q[k] == early[k] for k in ("group", "instance", "corpus")
            )
            yield dict(
                task=emit.D,
                key="/".join((q["corpus"], view, mode)),
                position=i,
                group=q["group"],
                variant=q["instance"],
                metric="exact",
                independent=prior,
                shared=grade(row),
            )
    assert not trials and not truth


def summaries(rows):
    by = defaultdict(list)
    for item in rows:
        by[item["key"]].append(item)
    summary = {}
    for k, items in by.items():
        section = items[0]["task"]
        overview = {}
        for case in ("independent", "shared"):
            v = [x[case] for x in items]
            if section == emit.A:
                overview[case] = {name: sum(x[name] for x in v) for name in v[0]}
            elif section == emit.T:
                raw = {
                    field: sum(x[field] for x in v)
                    for field in (
                        "complete",
                        "parts",
                        "empty",
                        "found",
                        "common",
                        "supplied",
                        "hit",
                        "shown",
                        "exact",
                    )
                }
                raw.update(
                    sequences=sum(x[case]["sequence"] for x in items if x["eligible"]),
                    eligible=sum(x["eligible"] for x in items),
                    whole_stopped=sum(x["parts"] == x["complete"] for x in v),
                )
                overview[case] = raw
            elif section == emit.D:
                table = defaultdict(dict)
                for item in items:
                    cell = table[item["group"]]
                    assert item["variant"] not in cell
                    cell[item["variant"]] = item[case]["exact"]
                n, m = dd.sources.SIZES[k.split("/")[0]]
                assert len(table) == n and all(
                    len(block) == m for block in table.values()
                )
                overview[case] = dict(
                    **{field: sum(x[field] for x in v) for field in v[0]},
                    complete_families=sum(all(g.values()) for g in table.values()),
                )
            else:
                raise ValueError("Unknown task")
        summary[k] = overview
    return summary
