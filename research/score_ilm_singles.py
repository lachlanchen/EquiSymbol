"""Paired evaluation on photographed historical marks, preserving both readers."""

from contextlib import ExitStack
from collections import Counter, defaultdict
from time import perf_counter
import sys

from research import read_ilm_singles as optical, issue_ilm_singles as emit
from research import score_ilm_library as previous
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt
from radial.stream_edition import portfolio
from dataclasses import replace

data = emit.data
art = previous.art
SEED = 8125235
PRIOR = "ce922dfc1058c5c8bfb382bdb86241730582db4308586253455a689891599dcd"
NOTE = emit.BASE / "result.json"
ROWS = emit.BASE / "grades.jsonl.gz"
CODE = (
    "research/score_ilm_singles.py",
    "research/grade_stream_dialogue.py",
    "research/grade_stream_illustrated.py",
    "research/score_stream_written_answers.py",
)
ORDERS = ("en", "zh")
TESTS = (
    ("continued", "main"),
    ("original", "main"),
    ("original", "pictures"),
    ("original", "name"),
    ("original", "tone"),
    ("original", "grounded"),
    ("continued", "pictures"),
)


def labels():
    doc = data.authorize(emit.fit.PANEL)
    src = data.plan.Sources()
    seen = set()
    imgs, planes = set(), set()
    with ExitStack() as stack:
        fit = stack.enter_context(data.shelf.reader())
        books = {k: data.Edition(k, fit, stack) for k in data.SPLITS}
        for p, k, r in zip(
            data.requests(emit.fit.PANEL),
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
            tone, origin, _ = data.panel.edition.references(page)
            assert k["pronunciation"] == tone.text and k["statement"] == origin.quote()
            views = data.panel.views(books[k["split"]], portfolio(page))
            assert k["images"] == [g.digest for g in views] and k["planes"] == list(
                map(data.panel.plane, views)
            )
            assert not imgs.intersection(k["images"]) and not planes.intersection(k["planes"])
            imgs.update(k["images"])
            planes.update(k["planes"])
            assert p == data.render(src, books[k["split"]], page, k["order"], k["split"], k["ordinal"])
            yield k, page, origin


def grade(pin):
    doc = optical.verified(pin)
    assert sha(previous.RESULT) == PRIOR
    earlier = read(previous.RESULT)
    originals = list(load_rows(previous.GRADES, earlier["grades"]))
    assert earlier["interpreter"] == optical.PRIOR
    saved = list(load_rows(data.previous.ROWS, read(data.previous.NOTE)["visits"]))
    initial = art.former.sources()
    evidence = list(labels())
    assert len(evidence) == 256 and len(initial) == 256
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
            label = evidence[128 * data.SPLITS.index(part) + family]
            assert (label[0]["ordinal"], label[0]["split"]) == (family, part)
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
        if part == "previous":
            assert grades["original"] == originals[uid]["grades"]["selected"]
            assert grades["original_unique"] == originals[uid]["grades"]["selected_unique"]
            assert hashes["original"] == originals[uid]["actual"]["selected"]["hash"]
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


def counts(rows):
    if not rows:
        return dict(n=0)
    totals = {}
    for arm in rows[0]["grades"]:
        e = Counter()
        family = defaultdict(list)
        for r in rows:
            flags = r["grades"][arm]
            e.update({k: int(v) for k, v in flags.items()})
            family[r["family"]].append(flags["main"])
            if arm in r["appearance"]:
                e["head_" + r["appearance"][arm]] += 1
                e["stop_" + r["stop"][arm]] += 1
        e.update(
            all_correct=sum(all(vals) for vals in family.values()),
            any_correct=sum(any(vals) for vals in family.values()),
        )
        totals[arm] = e
    return dict(n=len(rows), families=len(family), totals=totals)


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
    out["paired"] = {}
    for other, field in TESTS:
        x = [r["grades"]["single"][field] for r in rows]
        y = [r["grades"][other][field] for r in rows]
        test = art.exams.interval(units, x, y, seed=SEED, draws=10000)
        for name, sgn in (("first_gain", 1), ("first_loss", -1)):
            test[name] = next(
                (r["uid"] for r, lhs, rhs in zip(rows, x, y, strict=True) if int(lhs) - int(rhs) == sgn),
                None,
            )
        out["paired"][field + "_" + other] = test
    return out


def summary(rows):
    checks = {}
    metrics = {}
    for split in data.SPLITS:
        group = {}
        for layout in data.LAYOUTS:
            items = [r for r in rows if (r["split"], r["layout"]) == (split, layout)]
            assert [r["uid"] for r in items] == list(range(512))
            m = compare(items)
            group[layout] = m
            checks[split + "_" + layout + "_pictures"] = (
                m["paired"]["pictures_original"]["interval"][0] > -0.03
            )
            if layout == "intact":
                for arm in ("original", "continued"):
                    checks[split + "_better_" + arm] = m["paired"]["main_" + arm]["interval"][0] > 0
                    for lang in ORDERS:
                        n = m[lang]["totals"]
                        checks[split + "_" + lang + "_better_" + arm] = (
                            n["single"]["main"] > n[arm]["main"]
                        )
        metrics[split] = group
    items = [r for r in rows if r["split"] == "previous"]
    assert [r["uid"] for r in items] == list(range(1024)) and len(rows) == 3072
    metrics["previous"] = compare(items)
    checks["retained"] = metrics["previous"]["paired"]["main_original"]["delta"] >= 0
    return dict(metrics=metrics, checks=checks, offer=all(checks.values()))


def main(pin):
    start = perf_counter()
    root = cpu()
    if NOTE.exists() or ROWS.exists():
        raise FileExistsError(NOTE)
    rows = list(grade(pin))
    report = summary(rows)
    key = save_rows(ROWS, rows)
    assert list(load_rows(ROWS, key)) == rows
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(
        NOTE,
        dict(
            interpretation=pin,
            previous=PRIOR,
            protocol=data.PROTOCOL,
            panel=emit.fit.PANEL,
            seed=SEED,
            draws=10000,
            code={k: sha(k) for k in CODE},
            grades=key,
            cost=cost,
            **report,
        ),
    )
    print(sha(NOTE), report["checks"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
