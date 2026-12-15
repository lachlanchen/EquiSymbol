"""Paired evaluation on photographed historical marks, preserving both readers."""

from contextlib import ExitStack
from collections import Counter, defaultdict
from time import perf_counter
import sys

from research import (
    read_ilm_refinement as optical,
    emit_ilm_refinement as emit,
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
SEED = 8125236
PRIOR = "889a2059b4160c861104f6ba5e815edb983b6aeecbd6a21416877ee91472db3b"
NOTE = emit.BASE / "result.json"
ROWS = emit.BASE / "grades.jsonl.gz"
CODE = (
    "research/score_ilm_refinement.py",
    "research/grade_stream_dialogue.py",
    "research/grade_stream_illustrated.py",
    "research/score_stream_written_answers.py",
)
ORDERS = ("en", "zh")


def labels():
    doc = data.authorize(emit.PANEL)
    src = data.plan.Sources()
    seen = set()
    imgs, planes = set(), set()
    with ExitStack() as stack:
        fit = stack.enter_context(data.shelf.reader())
        books = {k: data.Edition(k, fit, stack) for k in data.SPLITS}
        for p, k, r in zip(
            data.requests(emit.PANEL),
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
    assert sha(earlier_test.NOTE) == PRIOR
    past = read(earlier_test.NOTE)
    originals = iter(load_rows(earlier_test.ROWS, past["grades"]))
    assert past["interpretation"] == optical.PRIOR
    prev = earlier_test.data.previous
    saved = list(load_rows(prev.ROWS, read(prev.NOTE)["visits"]))
    initial = art.former.sources()
    evidence = list(labels())
    held = list(earlier_test.labels())
    assert len(evidence) == 512 and len(initial) == len(held) == 256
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
            label = (
                evidence[256 * data.SPLITS.index(part) + family]
                if part in data.SPLITS
                else held[128 * data.SPLITS.index(part[4:]) + family]
            )
            assert (label[0]["ordinal"], label[0]["split"]) == (family, part.removeprefix("old_"))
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
        if part not in data.SPLITS:
            verified = next(originals)
            assert (verified["split"], verified["uid"], verified["layout"]) == (
                part.removeprefix("old_"),
                uid,
                layout,
            )
            assert all(hashes[k] == v for k, v in verified["hash"].items())
            for key, tally in verified["grades"].items():
                assert all(grades[key][k] == v for k, v in tally.items())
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

    assert next(originals, None) is None


def counts(rows):
    if not rows:
        return dict(n=0)
    totals = {}
    for arm in rows[0]["grades"]:
        e = Counter()
        family = defaultdict(list)
        strict = defaultdict(list)
        for r in rows:
            flags = r["grades"][arm]
            e.update({k: int(v) for k, v in flags.items()})
            family[r["family"]].append(flags["main"])
            strict[r["family"]].append(flags["strict"])
            if arm in r["appearance"]:
                e["head_" + r["appearance"][arm]] += 1
                e["stop_" + r["stop"][arm]] += 1
        e.update(
            strict_all=sum(all(g) for g in strict.values()),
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
    paired = {}
    for arm in emit.HEADS:
        for other in ("original", "continued", "single", "full"):
            if arm == other:
                continue
            for field in ("strict", "main", "pictures", "name", "tone", "initial", "grounded"):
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
    accepted = {}
    checks = {}
    for arm in emit.HEADS:
        probes = {}
        for s in data.SPLITS:
            for k in data.LAYOUTS:
                c = metrics[s + "_" + k]["paired"]
                probes[s + "_" + k + "_pictures"] = c[arm + "_pictures_original"]["interval"][0] > -0.03
            intact = metrics[s + "_intact"]
            for other in ("original", "continued"):
                for field in ("strict", "main"):
                    key = arm + "_" + field + "_" + other
                    probes[s + "_" + key] = intact["paired"][key]["interval"][0] > 0
                    for language in ("en", "zh"):
                        pair = intact[language]["totals"]
                        probes[s + "_" + language + "_" + key] = pair[arm][field] > pair[other][field]
            if arm == "rank4":
                probes[s + "_strict_vs_full"] = (
                    intact["paired"]["rank4_strict_full"]["interval"][0] > -0.01
                )
        previous = metrics["previous_selected"]["totals"]
        probes["retained"] = previous[arm]["main"] >= previous["original"]["main"]
        checks[arm] = probes
        accepted[arm] = all(probes.values())
    policy = "original" if not accepted["full"] else "rank4" if accepted["rank4"] else "full"
    return checks, policy


def main(pin):
    start = perf_counter()
    root = cpu()
    if NOTE.exists() or ROWS.exists():
        raise FileExistsError(NOTE)
    rows = list(grade(pin))
    key = save_rows(ROWS, rows)
    assert len(rows) == emit.N and list(load_rows(ROWS, key)) == rows
    metrics = {}
    for part in emit.GROUPS:
        for layout in ("selected",) if part == "previous" else data.LAYOUTS:
            x = [r for r in rows if (r["split"], r["layout"]) == (part, layout)]
            size = 512 if part.startswith("old_") else 1024
            assert [r["uid"] for r in x] == list(range(size))
            metrics[part + "_" + layout] = compare(x)
            print(part, layout, flush=True)
    probes, policy = decide(metrics)
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    note = dict(
        interpretation=pin,
        previous=PRIOR,
        protocol=data.PROTOCOL,
        panel=emit.PANEL,
        seed=SEED,
        draws=10000,
        code={k: sha(k) for k in CODE},
        grades=key,
        cost=cost,
        metrics=metrics,
        checks=probes,
        policy=policy,
    )
    write(NOTE, note)
    print(sha(NOTE), policy, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
