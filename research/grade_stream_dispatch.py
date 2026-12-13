"""Does question-only dispatch preserve dictionary fields and picture order together?"""

from __future__ import annotations
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

from research import emit_stream_dispatch as run
from research import grade_stream_order as before
from research import audit_stream_order as reference
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

BASE = "ad9baf49e88aeebc6788780da962c65ce8529a1d490287be777c6fd9cdf03957"
CHECK = "714c57b51556f7d91119ce7f6eb9afe134eff24e45b3923d422fd959fa28c97d"
RESULT = run.fit.OUT / "result.json"
LOCAL = run.PRIVATE / "graded"
docs = run.docs
SEED = 125391
ROSTERS = ("history", "fresh", "plain", "order", "dev", "test")


def anchors():
    if not __debug__ or sha(before.RESULT) != BASE or sha(reference.VERIFIED) != CHECK:
        raise ValueError("Need the original terminal answers and recount")
    assert read(before.RESULT)["freeze"] == run.BASE and sha(before.old.RESULT) == before.BASE
    return before.checks() | {
        str(k): sha(k)
        for k in (
            before.RESULT,
            reference.VERIFIED,
            "research/grade_stream_dispatch.py",
            "research/emit_stream_dispatch.py",
            "research/grade_stream_order.py",
        )
    }


def existing():
    v = read(before.RESULT)
    return list(load_rows(before.PRIVATE / "ledger.jsonl.gz", v["grades"]))


def resolve(joint, pack, source, record, folder):
    requests, roster, pages, ordinary = source
    visits, additional, outputs, extras = record
    inventory = {}
    prepared = []
    for j, p in enumerate(pages + extras):
        cells = docs.reopen(joint, docs.FOLDER if j < len(pages) else run.ROOT / pack, p["sha"])
        line, glyphs = docs.inspect(cells)
        ids = tuple(inventory.setdefault(g.digest, len(inventory)) for g in glyphs)
        assert p["bank"] == [g.digest for g in glyphs]
        prepared.append((line, glyphs, ids))
    questions = []
    titles = []
    seen = set()
    selections = []
    stack, db = docs.openbooks()
    with stack:
        for question, visit in zip(requests, visits, strict=True):
            i = len(questions)
            text = run.restored(joint, pack, question).project()
            questions.append(text)
            expected = before.bind_plain(joint.alphabet.encode, text, title=True).prompt
            assert tuple(question["lookup"]) == expected and question["index"] == i
            reply = before.restore_answer(joint, visit["call"], expected, (), [], 96)
            key = reply["raw"] if reply["valid"] and reply["stop"] == "eos" else None
            assert visit["selection"] == key
            original = roster[question["article"]]
            shelf = db[original["repository"]]
            page = shelf.lookup(key)
            actual = before.h(page.text()) if page else None
            good = original["record"] == actual
            j = visit["article"]
            assert (
                visit["equivalent"] == good
                and visit["record"] == actual == (pages + extras)[j]["record"]
            )
            assert (j == original["given"]) if good else (j >= len(pages))
            if j not in seen:
                items = before.portfolio(page) if page else ()
                samples = before.panel.previous.views(shelf, items) if items else ()
                assert [before.earlier.picture(g) for g in samples] == [
                    before.earlier.picture(g) for g in prepared[j][1]
                ]
                seen.add(j)
            titles.append(reply)
            selections.append((good, key))
    solved = {}
    answers = []
    size = sum(int(x["new"]) for x in roster)
    for j, (prompt, call) in enumerate(zip(ordinary + additional, outputs, strict=True)):
        page = prompt["article"]
        i = prompt["index"]
        view = prompt["view"]
        k = requests[i]["article"]
        if view == "consult":
            assert j >= len(ordinary) and not visits[i]["equivalent"]
            assert page == visits[i]["article"]
        elif view == "donor":
            assert (
                requests[i]["set"] in ("alternate", "history")
                and page == roster[(k + 1) % size]["given"]
            )
        else:
            assert page == roster[k][view]
        line, images, ids = prepared[page]
        typed = before.bind_page(joint.alphabet.encode, questions[i], line)
        assert tuple(prompt["prompt"]) == typed.prompt and (i, view) not in solved
        decoded = before.restore_answer(joint, call, typed.prompt, ids, images, 256)
        solved[i, view] = j
        answers.append(decoded)
    for i, v in enumerate(visits):
        if v["equivalent"]:
            assert (i, "consult") not in solved
            solved[i, "consult"] = solved[i, "given"]
    assert len(solved) == len(ordinary) + len(requests)
    ledger = save_rows(
        folder / (pack + ".jsonl.gz"),
        (
            dict(phase=phase, id=i, **a)
            for phase, rows in (("title", titles), ("reply", answers))
            for i, a in enumerate(rows)
        ),
    )
    stats = dict(
        titles=len(titles),
        replies=len(answers),
        logical=len(solved),
        images=sum(len(k["images"]) for k in answers),
        reply_stops=dict(Counter(a["stop"] for a in answers)),
        ledger=ledger,
    )
    return questions, selections, answers, solved, stats


def main_key(row):
    return row["cohort"], row["selection"], row["family"], row["language"], row["task"]


def pairwise(current, old, which):
    controls = {(r["arm"], main_key(r)): r["grade"]["main"] for r in old if r["cohort"] == which}
    rows = [r for r in current if r["cohort"] == which]
    ids = None
    table = {}
    for view in dict.fromkeys(r["selection"] for r in rows):
        selected = [r for r in rows if r["selection"] == view]
        groups, data = before.group_shape(selected, which)
        if ids is None:
            ids = groups
        assert ids == groups
        reference = {}
        for arm in ("early", "inherited"):
            refs = [dict(r, grade=dict(main=controls[arm, main_key(r)])) for r in selected]
            reference[arm] = before.group_shape(refs, which)[1]["main"]
        n = len(groups)
        draws = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(10000, n))
        table[view] = {}
        for z, language in enumerate(("all",) if which in ("dev", "test") else ("en", "zh")):
            ok = data["main"][:, z, :].all(1)
            counts = {k: int(x[:, z, :].all(1).sum()) for k, x in data.items()}
            comparisons = {
                arm: before.interval(ok, raw[:, z, :].all(1), draws) for arm, raw in reference.items()
            }
            table[view][language] = dict(
                both=counts, each=data["main"][:, z, :].sum(0).tolist(), changes=comparisons
            )
    return dict(families=len(ids), views=table)


def decision(table, previous, earliest):
    def number(k, v, lang):
        return table[k]["views"][v][lang]["both"]["main"]

    flags = {}
    for lang in ("en", "zh"):
        for kind in ("history", "fresh"):
            key = kind + "_" + lang
            n = table[kind]["families"]
            flags[key] = 10 * number(kind, "consult", lang) >= 7 * n
            flags[key + "_move"] = 20 * (number(kind, "given", lang) - number(kind, "moved", lang)) <= n
            flags[key + "_donor"] = number(kind, "donor", lang) == 0
        primary = previous["fresh"]["readers"]["early"]["consult"]["main"][lang]["complete"]
        flags["fresh_" + lang + "_transfer"] = (
            50 * (primary - number("fresh", "consult", lang)) <= table["fresh"]["families"]
        )
        original = earliest["order"]["counts"]["prior"]["given"]["main"]["both"][lang]["right"]
        flags["order_" + lang] = (
            20 * (original - number("order", "given", lang)) <= table["order"]["families"]
        )
    for kind in ("dev", "test"):
        original = previous[kind]["readers"]["inherited"]["consult"]["main"]["all"]["complete"]
        flags[kind] = 20 * (original - number(kind, "consult", "all")) <= table[kind]["families"]
    for kind, view, lang in (("order", "given", "en"), ("test", "consult", "all")):
        flags[kind + "_improvement"] = (
            table[kind]["views"][view][lang]["changes"]["early"]["interval"][0] > 0
        )
    return dict(checks=flags, approved_for_browser=all(flags.values()), promotion_requires_browser=True)


def grade(sources, outputs, traces):
    keys = before.old.verifiable()
    rows = before.old.score(sources["original"], {"shared": outputs["original"]}, keys)
    rows.extend(before.fresh_score(sources["fresh"], {"shared": outputs["fresh"]}, keys[0][1]))
    routes = {k: Counter() for k in ROSTERS}
    overtime = Counter()
    for r in rows:
        kind = r["cohort"]
        pack = "fresh" if kind in ("plain", "fresh") else "original"
        response = traces[pack][2][r["reply"]]
        r["route"] = response["route"]
        if r["selection"] == "consult":
            routes[kind][r["route"]] += 1
        raw = r["grade"]["main"]
        over = kind in ("dev", "test") and len(response["actions"]) > 112
        r.update(raw_main=raw, over=over)
        if over:
            r["grade"]["main"] = False
            overtime[kind] += 1
    return rows, dict(routes={k: dict(x) for k, x in routes.items()}, excess_logical=dict(overtime))


def main(pin):
    start = perf_counter()
    cg = cpu()
    fixed = anchors()
    assert not RESULT.exists() and not LOCAL.exists()
    freeze, sources, traces = run.verify(pin)
    joint = docs.language()[1]
    with TemporaryDirectory(dir=run.PRIVATE) as temp:
        path = Path(temp)
        outputs = {p: resolve(joint, p, sources[p], traces[p], path) for p in run.trial.PACKS}
        records, meta = grade(sources, outputs, traces)
        reference_rows = existing()
        assert len(records) == 15616 and len(reference_rows) == 3 * len(records)
        metrics = {k: pairwise(records, reference_rows, k) for k in ROSTERS}
        action = decision(metrics, read(before.RESULT)["metrics"], read(before.old.RESULT)["metrics"])
        data = save_rows(path / "ledger.jsonl.gz", records)
        assert fixed == anchors() and freeze["fit"] == run.MODEL
        path.rename(LOCAL)
    result = dict(
        bindings=fixed,
        freeze=pin,
        fit=run.MODEL,
        replay={k: v[-1] for k, v in outputs.items()},
        grades=data,
        n=len(records),
        **meta,
        metrics=metrics,
        decision=action,
        seed=SEED,
        cost=receipt(cg, start),
    )
    write(RESULT, result)
    print("complete", sha(RESULT), action, result["routes"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
