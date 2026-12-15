"""Paired evaluation on photographed historical marks, preserving both readers."""

from contextlib import ExitStack
from research.score_ilm_refinement import counts
from time import perf_counter
import sys

from research.pointer_width import read as optical, draw as emit
from research import (
    score_ilm_singles as earlier_test,
)
from research import score_ilm_library as previous
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt
from radial.stream_edition import portfolio
from dataclasses import replace

data = emit.data
art = previous.art
SEED = 8125239
PRIOR = "7c1acdbaef8e221488c76960fad7e437569fa06092eabdfc25dabaad8a64e309"
NOTE = emit.BASE / "result.json"
ROWS = emit.BASE / "grades.jsonl.gz"
CODE = (
    "research/score_ilm_refinement.py",
    "research/pointer_width/score.py",
    "research/grade_stream_dialogue.py",
    "research/grade_stream_illustrated.py",
    "research/score_stream_written_answers.py",
)
ORDERS = ("en", "zh")


def labels(panel):
    doc = data.authorize(panel)
    src = data.plan.Sources()
    seen = set()
    imgs, planes = set(), set()
    with ExitStack() as stack:
        fit = stack.enter_context(data.shelf.reader())
        books = {k: data.Edition(k, fit, stack) for k in data.SPLITS}
        for p, k, r in zip(
            data.requests(panel),
            load_rows(data.LABELS, doc["labels"]),
            doc["cases"],
            strict=True,
        ):
            assert data.project(p, k) == r
            base = fit.lookup(k["head"])
            assert base.head == k["head"] and data.h(base.text()) == k["record"]
            assert k["family"] == base.group and base.group not in seen
            seen.add(base.group)
            page = replace(base, pictures=tuple(k["items"]))
            tone, origin, _ = data.earlier.earlier.panel.edition.references(page)
            assert k["pronunciation"] == tone.text and k["statement"] == origin.quote()
            views = data.earlier.earlier.panel.views(books[k["split"]], portfolio(page))
            assert k["images"] == [g.digest for g in views] and k["planes"] == list(
                map(data.earlier.earlier.panel.plane, views)
            )
            assert not imgs.intersection(k["images"]) and not planes.intersection(k["planes"])
            imgs.update(k["images"])
            planes.update(k["planes"])
            assert p == data.earlier.earlier.render(
                src, books[k["split"]], page, k["order"], k["split"], k["ordinal"]
            )
            yield k, page, origin


def grade(pin):
    doc = optical.verified(pin)
    panel = emit.authenticated(doc["bind"]["raw"])["bindings"]["panel"]
    prev = earlier_test.data.previous
    saved = list(load_rows(prev.ROWS, read(prev.NOTE)["visits"]))
    initial = art.former.sources()
    evidence = {(k[0]["split"], k[0]["ordinal"]): k for k in labels(panel)}
    assert len(initial) == 256
    for item in load_rows(optical.ROWS, doc["readings"]):
        part = item["split"]
        uid = item["uid"]
        family = uid // 4
        session, reverse = divmod(uid % 4, 2)
        language = ORDERS[session]
        layout = item["layout"]
        q = dict(reverse=reverse, language=session, index=family)
        if part == "previous":
            label = initial[family]
            visit = art.visit_info(saved[uid]["visit"])
            layout_tag = "intact"
        else:
            assert layout in data.LAYOUTS
            label = evidence[part, family]
            visit = None
            layout_tag = layout
        head = label[0]["head"]
        grades = {}
        stops = {}
        hashes = {}
        appearance = {}
        for arm in emit.ARMS:
            output = item["outputs"][arm]
            for reader in ("reader", "unique"):
                key = arm if reader == "reader" else arm + "_unique"
                v = output[reader]
                grades[key] = art.former.score("native", layout_tag, q, label, v, visit)
                grades[key].update(
                    initial=bool(v["valid"] and v["raw"].startswith(head)),
                    strict=bool(grades[key]["main"] and v["raw"].startswith(head)),
                )
                if item["length"] > 4096:
                    assert not grades[key]["main"]
            a = output["reader"]
            stops[arm] = a["stop"]
            hashes[arm] = a["hash"]
            where = a["raw"].find(head)
            appearance[arm] = (
                "missing"
                if where < 0
                else "drawn"
                if where in {j for j, _ in a["confidence"]}
                else "lifted"
            )
        yield dict(
            split=part,
            layout=layout,
            family=family,
            uid=uid,
            language=language,
            reverse=reverse,
            exposure=None if visit else label[0]["fit"],
            new=None if visit else label[0]["new"],
            grades=grades,
            stop=stops,
            appearance=appearance,
            hash=hashes,
        )


def compare(rows):
    out = counts(rows)
    for name, keep in (
        ("en", lambda r: r["language"] == "en"),
        ("zh", lambda r: r["language"] == "zh"),
        ("both_new", lambda r: r["new"] == 2),
        ("family_seen", lambda r: r["exposure"] is True),
        ("other_family", lambda r: r["exposure"] is False),
    ):
        out[name] = counts([r for r in rows if keep(r)])
    units = [r["family"] for r in rows]
    paired = {}
    for arm in emit.HEADS:
        for other in ("original", "full", "narrow") if arm == "distilled" else ("original", "full"):
            if arm == other:
                continue
            for field in ("strict", "main", "pictures", "name", "tone", "initial", "grounded", "two"):
                left = [r["grades"][arm][field] for r in rows]
                right = [r["grades"][other][field] for r in rows]
                test = art.exams.interval(units, left, right, seed=SEED, draws=10000)
                for tag, d in (("first_gain", 1), ("first_loss", -1)):
                    test[tag] = next(
                        (
                            r["uid"]
                            for r, lhs, rhs in zip(rows, left, right, strict=True)
                            if int(lhs) - int(rhs) == d
                        ),
                        None,
                    )
                paired[arm + "_" + field + "_" + other] = test
    out["paired"] = paired
    return out


def decide(metrics):
    source = emit.prior.BASE / "result.json"
    assert sha(source) == PRIOR
    floor = read(source)["metrics"]["previous_selected"]["totals"]["full"]
    checks = {}
    for arm in ("distilled",):
        tests = {}
        for split in data.SPLITS:
            intact = metrics[split + "_intact"]
            for layout in data.LAYOUTS:
                for field in ("two", "pictures"):
                    r = metrics[split + "_" + layout]["paired"][f"{arm}_{field}_full"]
                    tests[f"{split}_{layout}_{field}"] = r["interval"][0] > -0.01
            for field in ("strict", "main", "grounded"):
                tests[f"{split}_{field}"] = (
                    intact["paired"][f"{arm}_{field}_full"]["interval"][0] > -0.01
                )
            tests[split + "_strict_gain"] = intact["paired"][arm + "_strict_original"]["interval"][0] > 0
            for lang in ORDERS:
                t = intact[lang]["totals"]
                tests[split + "_" + lang] = t[arm]["strict"] > t["original"]["strict"]
        for field in ("main", "grounded"):
            tests["previous_" + field] = (
                metrics["previous_selected"]["totals"][arm][field] >= floor[field] - 10
            )
        checks[arm] = tests
    return checks, next((arm for arm, tests in checks.items() if all(tests.values())), "full")


def main(pin):
    start = perf_counter()
    root = cpu()
    if NOTE.exists() or ROWS.exists():
        raise FileExistsError(NOTE)
    doc = optical.verified(pin)
    freeze = emit.authenticated(doc["bind"]["raw"])
    rows = list(grade(pin))
    key = save_rows(ROWS, rows)
    assert len(rows) == emit.size(freeze) and list(load_rows(ROWS, key)) == rows
    metrics = {}
    for part in emit.GROUPS:
        size = 1024 if part == "previous" else 4 * freeze["bindings"]["families"][part]
        for layout in ("selected",) if part == "previous" else data.LAYOUTS:
            x = [r for r in rows if (r["split"], r["layout"]) == (part, layout)]
            assert [r["uid"] for r in x] == list(range(size))
            metrics[part + "_" + layout] = compare(x)
            print(part, layout, flush=True)
    probes, policy = decide(metrics)
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(
        NOTE,
        dict(
            interpretation=pin,
            previous=PRIOR,
            protocol=data.PROTOCOL,
            panel=freeze["bindings"]["panel"],
            seed=SEED,
            draws=10000,
            code={k: sha(k) for k in CODE},
            grades=key,
            cost=cost,
            metrics=metrics,
            checks=probes,
            policy=policy,
        ),
    )
    print(sha(NOTE), policy, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
