"""Is the live view of the page identical for every single-user request?"""

from contextlib import ExitStack
from collections import Counter
from itertools import zip_longest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from statistics import median

import cv2
import torch
from equisymbol import reading as api
from equisymbol.visual_dialogue import live_layer, mixed, reading
from research.follow_ink import machine, project, serve, study
from research.follow_ink.study import LANGS, LIMIT, M, c

ROOT = Path("research/live_layer")
E = Path("evidence/stream-v1/live-layer")
W = Path(".local/stream-v1/live-layer")


def approved(pin):
    check = study.receipt("browser", pin)
    verdict = study.receipt("individual-result", check["decision"])
    original = study.receipt("individual", verdict["individual"])
    arm, weights, audit, seal = serve.selection(original["sight"], original["protocol"])
    if (
        not arm
        or not check["passed"]
        or not verdict["passed"]
        or arm != check["edition"]
        or arm != verdict["released"]
        or arm != original["selected"]
        or weights != original["weight"]
        or audit["freeze"] != original["freeze"]
    ):
        raise ValueError("No qualified reader")
    return arm, weights, original, seal


def history(model, cache):
    """Same pages and questions, two open tabs, growing histories, then no page."""
    books = [
        "On Tuesday the depot issued 38 helmets and 71 lamps. On Friday it issued 26 helmets and 54 lamps.",
        "On Tuesday the depot issued 38 helmets and 54 lamps. On Friday it issued 26 helmets and 71 lamps.",
    ]
    asks = [
        "How many lamps did the depot issue on Friday?",
        "What about Tuesday?",
        "And how many helmets on Friday?",
    ]
    results = []
    with ExitStack() as stack:
        tabs = [
            stack.enter_context(model.stream(reading.take(book).visual(), reuse=cache))
            for book in books
        ]
        tabs.append(stack.enter_context(model.stream(reuse=cache)))

        def answer(tab, name, q, follow):
            scores = []

            def observe(i, z):
                if i != len(scores):
                    raise ValueError("Inconsistent step order")
                scores.append(z.detach().clone())

            res, _ = mixed.write(tab, q, follow=follow, limit=LIMIT, inspect=observe)
            a = res.answer
            if len(scores) != len(a.feedback):
                raise AssertionError("Missing scores")
            results.append((name, a.record(), tab.trail, torch.cat(scores)))

        for j, q in enumerate(asks):
            for i, tab in enumerate(tabs[:2]):
                if j and tab.history is None:
                    # Preserve the capped predecessor and report the missing continuation.
                    continue
                answer(tab, f"page-{i}-{j}", q, j > 0)
            if j == 0:
                answer(
                    tabs[-1],
                    "plain",
                    "Translate into Chinese: The last train leaves at seven.",
                    False,
                )
    return results


def compare_history(a, b):
    items = []
    for x, y in zip_longest(a, b):
        if x is None or y is None or x[0] != y[0]:
            return dict(passed=False, items=items, incomplete=True)
        name, left, t0, s0 = x
        _, right, t1, s1 = y
        eq = s0.shape == s1.shape
        rows = s0.numel() if eq else 0
        item = dict(
            case=name,
            steps=len(left["feedback"]),
            same_answer=left == right,
            map_equal=t0 is t1 is None
            if name == "plain"
            else t0 is not None
            and t1 is not None
            and t0.grid == t1.grid
            and t0.rgb == t1.rgb
            and t0.digest == t1.digest,
            scores=rows,
            equal=int((s0 == s1).sum()) if eq else 0,
            max_error=float((s0 - s1).abs().max()) if eq else None,
        )
        items.append(item)
    ok = len(items) == 7 and all(
        x["map_equal"]
        and x["same_answer"]
        and x["scores"] > 0
        and x["equal"] == x["scores"]
        for x in items
    )
    return dict(passed=ok, items=items)


def compare_files(a, b, ma, mb):
    def records(p, m):
        f = "answers.jsonl.gz"
        return c.consume(p / f, m["files"][f])

    seen = 0
    losses = []
    decisions = 0
    scalars = 0
    for u, v in zip_longest(records(a, ma), records(b, mb)):
        if u is None or v is None:
            raise ValueError("Truncated answer archive")
        if u["row"] != v["row"] or u["view"] != v["view"]:
            raise ValueError("Unmatched addresses")
        for w in (u, v):
            w.pop("seconds")
        if u != v:
            losses.append(
                dict(
                    row=u["row"],
                    view=u["view"],
                    changed=[k for k in u if u[k] != v.get(k)],
                )
            )
        seen += 1
        decisions += len(u["record"]["feedback"])
        h, w = u["trace"]["shape"]
        scalars += h * w
    matched = ma["files"]["look.f32"] == mb["files"]["look.f32"]
    return dict(
        n=seen,
        decisions=decisions,
        scalars=scalars,
        equal_file=matched,
        passed=matched and not losses and seen == 1260,
        changed=losses,
    )


def panel(bank, reader):
    docs = project.material(bank.src, "panel")
    count = Counter()
    selected = []
    for index, doc in enumerate(docs):
        lang = bank.rows[index * 2]["lang"]
        if lang not in LANGS[:2] or count[lang] >= 16:
            continue
        count[lang] += 1
        page = reader.ingest(reading.png(project.picture_page(doc, False).image))
        for j, q in enumerate(doc["questions"]):
            r = bank.rows[index * 2 + j]
            if r["id"] != q["id"]:
                raise ValueError("Question order")
            for view, query in (
                ("photo", reading.png(project.picture_question(doc, q, False).image)),
                ("typed", q["ask"]),
            ):
                selected.append((lang, r["row"], view, page, reader.ingest(query)))
    if len(selected) != 128 or sorted(count.values()) != [16, 16]:
        raise ValueError("Timing panel")
    return selected


def clock(model, cases):
    records = []
    before = machine.sample(0)
    t0 = machine.now()
    for _, _, _, page, ask in cases:
        with model.stream(page.visual(), reuse=False) as line:
            turn, _ = mixed.write(line, ask, limit=LIMIT)
            records.append((turn.answer, line.trail))
    seconds = machine.now() - t0
    after = machine.sample(0)
    checksum = c.digest(c.orjson.dumps([(a.record(), t.digest) for a, t in records]))
    return dict(
        seconds=seconds,
        n=len(cases),
        decisions=sum(len(a.feedback) for a, t in records),
        sha256=checksum,
        board=[before, after],
        joules=machine.consumed(before, after),
    )


def timed(readers, cases):
    chosen = [r for k in LANGS[:2] for r in [x for x in cases if x[0] == k][:4]]
    warm = {k: clock(m, chosen) for k, m in readers.items()}
    full = {k: [] for k in readers}
    for i in range(4):
        order = list(readers) if i % 2 == 0 else list(reversed(readers))
        for name in order:
            r = clock(readers[name], cases)
            full[name].append(r)
            print(i, name, round(r["seconds"], 3), r["decisions"], flush=True)
    times = {k: median(i["seconds"] for i in v) for k, v in full.items()}
    same = (
        len({v["sha256"] for v in warm.values()}) == 1
        and len({r["sha256"] for v in full.values() for r in v}) == 1
    )
    return dict(
        passed=same and times["live"] < times["ordinary"],
        same=same,
        warm=warm,
        runs=full,
        median=times,
        ratio=times["ordinary"] / times["live"],
    )


def run(pin, rule):
    cv2.setNumThreads(1)
    tick = study.start("live-layer", budget=20)
    c.check(E / "protocol.md", rule)
    dest = E / "result.json"
    if dest.exists() or W.exists():
        raise FileExistsError("Preserve existing evidence")
    arm, weights, old, seal = approved(pin)
    out = dict(
        browser=pin,
        rule=rule,
        arm=arm,
        weights=weights,
        bindings=c.pins(
            [
                study.E / "browser.json",
                E / "protocol.md",
                ROOT / "measure.py",
                study.R / "serve.py",
                "equisymbol/reading.py",
                *(
                    M / (k + ".py")
                    for k in (
                        "lookback",
                        "flow",
                        "surface",
                        "session",
                        "network",
                        "page_path",
                        "live_layer",
                        "mixed",
                        "public",
                        "print_page",
                        "reading",
                    )
                ),
            ]
        ),
    )
    with TemporaryDirectory(dir=study.W) as t, project.Bank(
        seal["projection"], "panel"
    ) as bank:
        original = serve.OUTPUT / arm
        serve.verify(bank, original, old["runs"][arm], arm)
        stored = Path(t) / "fast"
        begin = perf_counter()
        with api.open_reader(device="0", model="public") as base:
            plain = serve.upgrade(base, arm, weights)
            start = machine.now()
            resident = torch.cuda.memory_allocated()
            improved = api.Reader(live_layer.Reader(plain.model), camera=plain.camera)
            hot = machine.now()
            out.update(
                restore_s=start - begin,
                capture_s=hot - start,
                resident=resident,
                extra_bytes=torch.cuda.memory_allocated() - resident,
                reader=improved.model.about,
            )
            out["tabs"] = {}
            for reuse in (True, False):
                audit = compare_history(
                    history(plain.model, reuse), history(improved.model, reuse)
                )
                out["tabs"][str(reuse)] = audit
                print("interleaved", reuse, audit["passed"], flush=True)
            meta = serve.records(bank, improved, arm, stored)
            serve.verify(bank, stored, meta, arm)
            out["replay"] = meta
            out["parity"] = compare_files(original, stored, old["runs"][arm], meta)
            stamp = machine.now()
            cases = panel(bank, plain)
            out["prepare_s"] = machine.now() - stamp
            out["timing"] = timed(
                dict(ordinary=plain.model, live=improved.model), cases
            )
            out["peak"] = torch.cuda.max_memory_allocated()
            out["reserved"] = torch.cuda.max_memory_reserved()
            if out["peak"] > 19 << 30:
                raise MemoryError("GPU cap")
        c.verify(out["bindings"])
        stored.rename(W)
    out["passed"] = all(
        v["passed"] for v in (*out["tabs"].values(), out["parity"], out["timing"])
    )
    out["cost"] = c.cost(tick)
    c.save(dest, out)
    print("replay", out["passed"], c.sha(dest), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
