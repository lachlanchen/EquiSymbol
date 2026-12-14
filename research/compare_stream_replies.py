"""Regrade pictured replies on the same requests, with one physical intervention per arm.

This is a private aggregate-only join. Neither expected meanings nor names
enter a camera or controller. Every paid intervention must have emitted and
read all its required suites before any scores are available.
"""

from __future__ import annotations
from collections import defaultdict
from time import perf_counter
import sys

from research import read_stream_written_answers as writer, read_stream_cursive as compact
from research import read_stream_renderings as render
from research import score_stream_written_answers as exam
from research import score_stream_written_illustrations as art
from research import score_stream_written_transfer as marks
from research import stream_written_cases as plan
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

RELEASE = "58d6965b19e6f3ff994c6f29eb1d6e82b7286815e546cc4f22781047d220ad31"
OLD = {
    "exam": (exam, "32529e842ca5fb9e8f49a617c58fb7e4281fa1ed74dc9f42205078997afc923a"),
    "illustrated": (art, "5024af2f6ca2dc6ab6741e113d20e63a38ceba1e3f4d70225c3e300d73393eb4"),
    "transfer": (marks, "b6517ae64b271e87c04f8e223aa063c04606f209cdb51332e82f2df3b7361c51"),
}
PLANS = dict(
    reciprocal="b00e29ec3b8135810b6a092dc5190ee80348bc374e66e265ff61660fc66ba16e", **render.raw.DESIGNS
)
ARMS = dict(reciprocal=("tied", "separate"), **render.raw.STUDIES)
TASKS = dict(
    reciprocal=plan.SUITES, feedback=render.raw.tasks("distance"), direction=render.raw.tasks("uniform")
)
SEEDS = dict(reciprocal=8123054, feedback=exam.SEED, direction=8123454)
CODE = (
    "research/compare_stream_replies.py",
    "research/read_stream_cursive.py",
    "research/read_stream_renderings.py",
    "tests/test_compare_stream_replies.py",
)
BASELINE = "full"
ASSISTANT = "assistant"


def public(study):
    if study not in PLANS:
        raise ValueError("Unknown comparison")
    return plan.PUBLIC.parent / study


def result(study):
    return public(study) / "result.json"


def ledger(study):
    public(study)
    return plan.FOLDER.parent / study / "assessment.jsonl.gz"


def authenticated(study, pins):
    if (
        not __debug__
        or set(pins) != set(ARMS[study])
        or sha(public(study) / "design.md") != PLANS[study]
    ):
        raise ValueError("Complete study, including controls, required")
    registry = None
    records = {}
    related = compact if study == "reciprocal" else render
    for key, pin in pins.items():
        note, cohort = related.authenticated(key, pin)
        if set(note["outputs"]) != set(TASKS[study]):
            raise ValueError("Missing collection")
        if registry is not None:
            assert cohort == registry
        records[key] = note
        registry = cohort
    if related is render:
        assert all(
            note["bindings"]["pins"] == {k: v["bindings"]["predictions"] for k, v in records.items()}
            for note in records.values()
        )
    original, control = writer.authenticated(RELEASE)
    assert control == registry and original["bindings"]["predictions"] == render.raw.REFERENCE
    assert original["bindings"]["controls"] == compact.CONTROL == render.CONTROL
    for mod, identity in OLD.values():
        if sha(mod.RESULT) != identity:
            raise ValueError("The comparison needs the initial decision")
        first = read(mod.RESULT)
        expected = first["scripts" if mod == exam else "code"]
        if (
            first["interpreter"] != RELEASE
            or any(sha(k) != v for k, v in expected.items())
            or first["ledger"] != sha(mod.LEDGER)
        ):
            raise ValueError("Earlier assessment changed")

    # Every display interpretation originates in the same sealed primary answer.
    def streams(suite):
        if suite not in TASKS[study]:
            raise ValueError("Arm was not run")
        answers = {BASELINE: writer.responses(suite, original, registry)}
        for arm in ARMS[study]:
            for j, reading in enumerate(related.READERS):
                key = arm if not j else arm + "/" + reading
                answers[key] = related.responses(suite, records[arm], registry, reading)
        for case, group in zip(registry[suite], zip(*answers.values(), strict=True), strict=True):
            assert all(o["uid"] == case["uid"] for o in group)
            yield dict(zip(answers, group, strict=True))

    return streams, dict(
        plan=PLANS[study],
        controls={k: v for k, (_, v) in OLD.items()},
        reader=RELEASE,
        pins=pins,
        code={k: sha(k) for k in CODE},
    )


def prior(task):
    m, _ = OLD[task]
    return load_rows(m.LEDGER, read(m.RESULT)["ledger"])


def by_uid(stream):
    result = {}
    for row in stream:
        k = row[BASELINE]["uid"]
        if k in result:
            raise ValueError("Repeated request")
        result[k] = row
    return result


def usual(streams, extra):
    h, _, _ = exam.controls()
    reference = exam.old.labels(h)
    ready = by_uid(streams("exam"))
    other = by_uid(streams("questions")) if extra else {}
    assert len(ready) == 6976 and len(other) == (2048 if extra else 0)
    earlier = iter(prior("exam"))
    for task, items in reference.items():
        for prompt in items:
            uid = prompt["id"]
            full = ready.pop(uid)
            former = next(earlier)
            assert former["task"] == task and uid == former["id"] and prompt["unit"] == former["unit"]
            if task == "translate":
                parallel = [
                    q
                    for q in items
                    if (q["language"], q["origin"]) == (prompt["language"], prompt["origin"])
                ]
                wrong = parallel[(parallel.index(prompt) + 1) % len(parallel)]["answers"][0]
            else:
                wrong = None

            def judged(group):
                return {k: exam.grades(prompt, exam.converted(r), wrong) for k, r in group.items()}

            grades = judged(full)
            assert grades[BASELINE] == former["grades"]["writer"]
            assert full[BASELINE]["answer"]["hash"] == former["bytes"]
            grades[ASSISTANT] = former["grades"]["prior"]
            out = {k: former[k] for k in ("task", "tag", "side", "unit", "id")}
            yield dict(**out, grades=grades)
            if extra and task == "mlqa":
                grades = judged(other.pop(uid))
                assert grades[BASELINE] == former["grades"]["separate"]
                yield dict(out, task="fields", grades=grades)
    assert not ready and not other and next(earlier, None) is None


def materials(streams, search, shown):
    _, queries, _ = plan.books.projections(plan.transfer.SHEETS)
    prompts = by_uid(streams("illustrated")) if shown else {}
    visits = by_uid(streams("search")) if search else {}
    prior_rows = {(r["example"], r["layout"]): r for r in prior("illustrated")}
    assert len(prior_rows) == 4096 and len(queries) == 1024
    expected = art.former.sources()
    for i, q in enumerate(queries):
        assert i == q["index"] * 4 + q["language"] * 2 + q["reverse"]
        for view in (art.LAYOUTS if shown else ()) + ((art.LOOKUP,) if search else ()):
            former = prior_rows[i, view]
            record = expected[q["index"]]
            assert (
                former["index"] == q["index"]
                and former["reverse"] == q["reverse"]
                and former["language"] == art.former.LANGUAGES[q["language"]]
            )
            ask = view == art.LOOKUP
            observed = visits.pop(str(i)) if ask else prompts.pop(str(i) + "/" + view)
            scores = {}
            for arm, row in observed.items():
                v = art.visit_info(row["visit"]) if ask else None
                if ask:
                    assert (v["record"] is not None) == (row["request"] is not None)
                else:
                    assert row["visit"] is None and row["request"] is None
                res = art.former.score("native", "intact" if ask else view, q, record, row["answer"], v)
                if ask and not v["record"]:
                    assert not res["main"] and not res["entry"]
                scores[arm] = res
            assert observed[BASELINE]["answer"]["hash"] == former["hash"]
            assert scores[BASELINE] == former["writer"]
            scores[ASSISTANT] = former["prior"]
            yield dict(
                task="articles",
                tag=former["language"] + "/" + view,
                id=i,
                unit=q["index"],
                side=q["reverse"],
                grades=scores,
            )
    assert not prompts and not visits


def transfer(streams):
    rows = by_uid(streams("transfer"))
    source = marks.study
    manifest = read(source.STUDY)
    if sha(source.KEY) != manifest["key"]:
        raise ValueError("Protection changed")
    asks, enrolled = source.requests(marks.sweep.TRANSFER)
    _, joint = marks.controls.baseline.lexicon()
    ledger = iter(prior("transfer"))
    for request, address, key in zip(asks, enrolled["cases"], read(source.KEY), strict=True):
        rank = request["rank"]
        wanted = source.marks(joint, request["article"], request["digests"])
        assert len(wanted) == 2 and all(joint.known(g) is None for g in wanted)
        outputs = {}
        for side in (0, 1):
            for mode in source.TILES:
                for erase in (0, 1):
                    group = rows.pop(f"{rank}/{side}/{mode}/{erase}")
                    outputs[side, mode, erase] = {k: r["answer"] for k, r in group.items()}
        for r in marks.evaluate([(request, address, wanted, outputs)], [key]):
            old = next(ledger)
            assert {k: v for k, v in r.items() if k != "grades"} == {
                k: v for k, v in old.items() if k != "grades"
            }
            assert r["grades"][BASELINE] == old["grades"]["writer"]
            tag = "/".join([r["track"], r["language"], r["mode"], str(r["blank"])])
            yield dict(
                task="marks",
                tag=tag,
                id=f'{rank}/{r["side"]}',
                unit=rank,
                side=r["side"],
                grades=r["grades"],
            )
    assert not rows and next(ledger, None) is None


def comparisons(study, arms):
    pairs = []
    for arm in arms:
        if arm == BASELINE or arm == ASSISTANT:
            continue
        pairs.append((arm, BASELINE))
        if ASSISTANT in arms and "/" not in arm:
            pairs.append((arm, ASSISTANT))
        if "/" in arm:
            pairs.append((arm, arm.split("/")[0]))
    if study == "reciprocal":
        pairs += [("tied", "separate"), ("tied/teacher", "separate/teacher")]
    elif study == "direction":
        pairs += [("last", "first"), ("last", "uniform"), ("first", "uniform")]
    else:
        pairs += [("address", "distance")]
    if not all(x in arms and y in arms for x, y in pairs):
        raise ValueError("A comparison is missing")
    return list(dict.fromkeys(pairs))


def summarize(study, rows):
    task = rows[0]["task"]
    arms = tuple(rows[0]["grades"])
    fields = tuple(rows[0]["grades"][BASELINE])
    if not all(
        set(t["grades"]) == set(arms) and all(set(g) == set(fields) for g in t["grades"].values())
        for t in rows
    ):
        raise ValueError("Unequal grade fields")
    keys = [q["unit"] for q in rows]
    data = {}
    totals = {}
    for name in arms:
        report, raw = exam.aggregate(rows, name)
        if task in ("fields", "marks"):
            blocks = exam.paired(rows)
            raw["both"] = [
                int(all(v["grades"][name]["exact"] for v in pair.values())) for pair in blocks.values()
            ]
            report["both"] = sum(raw["both"])
        totals[name] = report
        data[name] = raw
    kept = (
        ("main", "name", "tone", "entry", "pictures")
        if task == "articles"
        else ("exact", "f1", "both", "chrf", "ended_chrf")
    )
    windows = {}
    for x, y in comparisons(study, arms):
        out = windows[x + "-" + y] = {}
        for k in kept:
            if k not in data[x]:
                continue
            units = list(dict.fromkeys(keys)) if k == "both" else keys
            out[k] = exam.interval(units, data[x][k], data[y][k], seed=SEEDS[study])
    return dict(n=len(rows), units=len(set(keys)), scores=totals, changes=windows)


def across(study, rows, metric, *, unit):
    raw = [list(g.values()) for g in rows.values()]
    if any(len(v) != len(raw[0]) for v in raw):
        raise ValueError("Layouts missing")
    names = tuple(raw[0][0]["grades"])
    scores = {k: [int(all(q["grades"][k][metric] for q in v)) for v in raw] for k in names}
    keys = [v[0][unit] for v in raw]
    return dict(
        n=len(keys),
        units=len(set(keys)),
        counts={k: sum(v) for k, v in scores.items()},
        changes={
            x + "-" + y: exam.interval(keys, scores[x], scores[y], seed=SEEDS[study])
            for x, y in comparisons(study, names)
        },
    )


def table(study, ledger):
    groups = defaultdict(lambda: defaultdict(list))
    for r in ledger:
        groups[r["task"]][r["tag"]].append(r)
    if "articles" in groups:
        articles = groups["articles"]
        for view in art.LAYOUTS + (art.LOOKUP,):
            if "en/" + view in articles:
                articles["all/" + view] = sorted(
                    articles["en/" + view] + articles["zh/" + view], key=lambda v: v["id"]
                )
                assert len(articles["all/" + view]) == 1024
    out = {}
    for task, parts in groups.items():
        sections = out[task] = {}
        for label, rows in parts.items():
            section = sections[label] = summarize(study, rows)
            if label.endswith("/intact") and task != "articles":
                other = parts[label.removesuffix("intact") + "exchanged"]
                assert [(x["unit"], x["side"]) for x in rows] == [(x["unit"], x["side"]) for x in other]
                section["exchange"] = {
                    k: exam.interval(
                        [r["unit"] for r in rows],
                        [r["grades"][k]["exact"] for r in rows],
                        [r["grades"][k]["exact"] for r in other],
                        seed=SEEDS[study],
                    )
                    for k in section["scores"]
                }
    if "illustrated" in TASKS[study]:
        for lang in ("en", "zh", "all"):
            cases = defaultdict(dict)
            for layout in art.LAYOUTS:
                for r in groups["articles"][lang + "/" + layout]:
                    assert layout not in cases[r["id"]]
                    cases[r["id"]][layout] = r
            assert all(set(r) == set(art.LAYOUTS) for r in cases.values())
            out["articles"][lang + "/joint"] = across(study, cases, "main", unit="unit")
    if "transfer" in TASKS[study]:
        mark = groups["marks"]
        for tag in {s.rsplit("/", 2)[0] for s in mark}:
            for blank in (0, 1):
                bundles = defaultdict(dict)
                for mode in ("pictures", "exchange"):
                    for r in mark[f"{tag}/{mode}/{blank}"]:
                        k = (r["side"], mode)
                        assert k not in bundles[r["unit"]]
                        bundles[r["unit"]][k] = r
                assert all(len(t) == 4 for t in bundles.values())
                out["marks"][tag + "/both/" + str(blank)] = across(study, bundles, "exact", unit="unit")
    return out


def eligible(study, tables):
    def contrast(task, tag, key, name, base=BASELINE):
        return tables[task][tag]["changes"][name + "-" + base][key]

    def low(task, tag, key, name, base=BASELINE):
        return contrast(task, tag, key, name, base)["interval"][0]

    def delta(task, tag, key, name):
        return contrast(task, tag, key, name)["delta"]

    def retrieval(name):
        return delta("articles", "all/" + art.LOOKUP, "main", name) >= 0

    decision = {}
    if study == "direction":
        checks = {
            "over_" + b: tables["articles"]["all/joint"]["changes"]["last-" + b]["interval"][0] > 0
            for b in ("first", "uniform", BASELINE)
        }
        for lang in ("en", "zh"):
            checks[lang] = all(
                contrast("articles", lang + "/intact", "main", "last", b)["delta"] >= 0
                for b in ("first", "uniform", BASELINE)
            )
        return {"last": dict(criteria=checks, scores_pass=all(checks.values()))}
    for name in (
        ARMS[study] if study == "feedback" else ("tied", "tied/teacher", "separate", "separate/teacher")
    ):
        checks = {}
        if study == "feedback":
            checks["lookup"] = retrieval(name)
            for lang in ("en", "zh"):
                checks[lang + "/opus"] = low("translate", lang + "/opus", "ended_chrf", name) > 0
                checks[lang + "/flores"] = delta("translate", lang + "/flores", "ended_chrf", name) >= 0
                checks[lang + "/mlqa"] = delta("mlqa", lang + "/intact", "exact", name) >= 0
                checks[lang + "/xquad"] = delta("xquad", lang, "exact", name) >= 0
        else:
            if "/" not in name:
                checks["lookup"] = retrieval(name)
            for lang in ("en", "zh"):
                checks[lang + "/exchange"] = (
                    tables["fields"][lang + "/intact"]["exchange"][name]["interval"][0] > 0
                )
                for task, tag in [
                    ("mlqa", lang + "/intact"),
                    ("xquad", lang),
                    ("numbers", lang),
                    ("mgsm", lang),
                    ("articles", lang + "/intact"),
                    ("translate", lang + "/opus"),
                    ("translate", lang + "/flores"),
                ]:
                    metric = {"translate": "ended_chrf", "articles": "main"}.get(task, "exact")
                    checks[task + "/" + tag] = low(task, tag, metric, name) > -0.03
            for k in tables["marks"]:
                if k.endswith(("/pictures/0", "/exchange/0")):
                    checks["image/" + k] = delta("marks", k, "exact", name) >= 0
                if k.endswith("/both/0"):
                    s = tables["marks"][k]["counts"]
                    checks["image/" + k] = s[name] >= s[BASELINE]
        decision[name] = dict(criteria=checks, scores_pass=all(checks.values()))
    return decision


def score(study, pins):
    streams, bind = authenticated(study, pins)
    names = TASKS[study]
    rows = []
    if "exam" in names:
        rows.extend(usual(streams, "questions" in names))
    if "illustrated" in names or "search" in names:
        rows.extend(materials(streams, "search" in names, "illustrated" in names))
    if "transfer" in names:
        rows.extend(transfer(streams))
    assert len(rows) == sum(read(plan.PUBLIC / (k + ".json"))["n"] for k in names)
    return rows, bind


def main(study, *digests):
    start = perf_counter()
    root = cpu()
    path = result(study)
    dest = ledger(study)
    if path.exists() or dest.exists():
        raise FileExistsError("Retain original comparisons")
    pins = dict(zip(ARMS[study], digests, strict=True))
    rows, bind = score(study, pins)
    tables = table(study, rows)
    decision = eligible(study, tables)
    assert authenticated(study, pins)[1] == bind
    digest = save_rows(dest, rows)
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        path,
        dict(
            bindings=bind,
            ledger=digest,
            rows=len(rows),
            tables=tables,
            decision=decision,
            cost=cost,
            draws=exam.TRIALS,
            seed=SEEDS[study],
        ),
    )
    print(path, sha(path), [(k, r["scores_pass"]) for k, r in decision.items()], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
