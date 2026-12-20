"""One scan, independent questions and honest charging of the initial page."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter
import sys

import cv2
import numpy as np
import torch
from PIL import Image

from equisymbol import on_page, reading as api
from equisymbol.visual_dialogue import ink, mixed, reading
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph
from research.follow_ink import machine, project, serve, study, closure
from research.follow_ink.study import c, LANGS, LIMIT, M


E = c.BASE / "independent-reading"
R = Path("research/independent_reading")
METHODS = ("fresh", "plane", "split")


def digest(x):
    return c.digest(c.orjson.dumps(x, option=c.orjson.OPT_SORT_KEYS))


def prior(package, interface):
    # The old CLI is an archive. Authenticate the physical output and all the
    # components used by the old writer. Record the new UI separately.
    data = c.read(study.E / "individual.json", package)
    history = c.read(study.E / "individual-result.json", interface)
    if (
        not history["passed"]
        or history["individual"] != package
        or history["released"] != "write"
        or data["selected"] != "write"
    ):
        raise ValueError("Reader failed release")
    c.verify(
        {k: v for k, v in data["bindings"].items() if k != "equisymbol/reading.py"}
    )
    return data, study.receipt("freeze", data["freeze"])


def sample(reader, source):
    start = perf_counter()
    item = reader.ingest(reading.png(source.image), page=True)
    cost = perf_counter() - start
    if ink.visual_hash(item.picture()) != ink.visual_hash(source.image):
        raise ValueError("Image changed")
    return item, cost


def opening(method, reader, paper):
    if method == "fresh":
        return nullcontext(reader)
    if method not in METHODS:
        raise ValueError("Unknown implementation")
    return on_page.opened(reader, paper, split=(method == "split"))


def issue(page, q, source=None):
    if source is None:
        reply = page.read(q, limit=LIMIT)
        if reply.turn.result.reused != page.prefix_length:
            raise ArithmeticError("Used a different prefix")
    else:
        reply = page.read(q, page=source, limit=LIMIT)
    if reply.turn.result.follow or reply.trail is None:
        raise ValueError("Not an independent answer on a page")
    return reply


def key(reply):
    a = reply.turn.result.answer
    return dict(
        record=digest(a.record()), trace=reply.trail.digest, source=reply.trail.rgb
    )


def score(x, reply, ref):
    a = reply.turn.result.answer
    record = c.orjson.loads(c.orjson.dumps(a.record()))
    raw = a.raw.strip_labels()
    payload = (
        a.displayed.payload
        if raw.fingerprint == a.displayed.ink.fingerprint
        else Carrier.make(lexicon(), raw).payload
    )
    fields = sorted(
        k
        for k in record.keys() | x["record"].keys()
        if record.get(k) != x["record"].get(k)
    )
    if c.digest(payload) != x["marks"]:
        fields.append("marks")
    if c.digest(a.displayed.payload) != x["packet"]:
        fields.append("packet")
    if reply.turn.result.prompt_positions != x["prefix"]:
        raise ArithmeticError("Different number of positions")
    old = x["record"]["feedback"]
    n = 0
    # After the first differing feedback the two histories have diverged.
    for former, r in zip(old, record["feedback"]):
        n += 1
        if former != r:
            break
    if n < 1:
        raise ArithmeticError("No common decision")
    actual = reply.trail.weights
    if ref.shape[1] != actual.shape[1]:
        raise ArithmeticError("Incomparable page grids")
    return dict(
        fields=fields,
        same_map=np.array_equal(ref, actual),
        n=len(actual),
        aligned=n,
        different_best=int((ref[:n].argmax(1) != actual[:n].argmax(1)).sum()),
        max_drift=float(np.max(np.abs(ref[:n] - actual[:n]))),
        positions=reply.turn.result.reused,
        **key(reply),
    )


def summary(rows):
    changed = [x for x in rows if x["fields"]]
    return dict(
        n=len(rows),
        identical=len(rows) - len(changed),
        same_map=sum(r["same_map"] for r in rows),
        first=next(iter(changed), None),
        fields=Counter(k for r in changed for k in r["fields"]),
        max_drift=max(x["max_drift"] for x in rows),
        **{
            k: sum(x[k] for x in rows)
            for k in ("aligned", "different_best", "positions")
        },
        decisions=sum(r["n"] for r in rows),
    )


@dataclass
class Article:
    page: object
    items: list
    lang: str


def reversed_check(reader, method, article, records):
    # Reopening a page never loads any of its previous answers.
    with opening(method, reader, article.page) as page:
        for q, x, _ in reversed(article.items):
            out = issue(page, q)
            if key(out) != {
                k: records[x["batch"]][k] for k in ("record", "trace", "source")
            }:
                raise ArithmeticError("Answers depend on previous question")
    return len(article.items)


def edit(reader, article):
    p = article.page
    if len(p.glyphs) < 1:
        raise ValueError("No mark to edit")
    first = p.glyphs.cells[0]
    change = Glyph.from_image(
        Image.new("RGB", (first.width, first.height), (193, 31, 115))
    )
    old = ink.visual_hash(p.picture())
    q = article.items[0][0]
    changed = p.replace(0, change)
    new = ink.visual_hash(changed.picture())
    if new == old:
        raise ArithmeticError("No changed mark")
    with opening("split", reader, p) as original:
        before = key(issue(original, q))
        with opening("split", reader, changed) as update:
            after = key(issue(update, q))
            if original._line.head is update._line.head:
                raise ValueError("Reused changed plane")
        confirm = key(issue(original, q))
    if before["source"] != old or after["source"] != new or before != confirm:
        raise ArithmeticError("Modified the original page")
    return dict(before=before, after=after, original_again=confirm)


def articles(bank, meta):
    docs = project.material(bank.src, "panel")
    old = serve.OUTPUT / "write"
    serve.verify(bank, old, meta, "write")
    f = "answers.jsonl.gz"
    groups = defaultdict(list)
    for x in c.consume(old / f, meta["files"][f]):
        doc = docs[x["row"] // 2]
        if x["key"] != doc["key"] or x["lang"] not in LANGS[:2]:
            raise ArithmeticError("Old source address changed")
        target = doc["donor"] if x["view"] == "exchanged" else doc["key"]
        groups[target].append((x, doc))
    with (old / "look.f32").open("rb") as maps:
        for d in docs:
            if d["key"] not in groups:
                continue
            yield (
                d,
                [
                    (x, q, closure.attention(maps, x["trace"]))
                    for x, q in groups.pop(d["key"])
                ],
            )
    if groups:
        raise ValueError("Missing pages")


def compare(bank, meta, reader):
    clocks = Counter()
    kept, ledger = [], []
    tally = Counter()
    reverse = Counter()
    edited = None
    start = machine.now()
    for doc, rows in articles(bank, meta):
        lang = rows[0][0]["lang"]
        tally[lang] += 1
        page, cost = sample(reader, project.picture_page(doc, False))
        clocks["page_s"] += cost
        asks = {}
        items = []
        for x, subject, original in rows:
            typ = x["view"] == "typed"
            sig = x["row"], typ
            if sig not in asks:
                q = subject["questions"][x["row"] % 2]
                if q["id"] != x["id"]:
                    raise ArithmeticError("Missing original question")
                if typ:
                    asks[sig] = reader.ingest(q["ask"])
                else:
                    asks[sig], elapsed = sample(
                        reader, project.picture_question(subject, q, False)
                    )
                    clocks["question_s"] += elapsed
            items.append((asks[sig], x, original))
        article = Article(page, items, lang)
        if tally[lang] <= 16:
            selected = sorted(
                (v for v in items if v[1]["view"] != "exchanged"),
                key=lambda v: (v[1]["row"], v[1]["view"]),
            )
            if len(selected) != 4:
                raise ArithmeticError("Need both questions in both formats")
            kept.append(Article(page, selected, lang))
        if not ledger:
            edited = edit(reader, article)
        for method in ("plane", "split"):
            records = {}
            with opening(method, reader, page) as unit:
                for q, x, ref in items:
                    # Verify the original full prompt and both pixel grids.
                    plan = mixed.plan(
                        reader.model.proc, q, source=unit._line.source, mode="auto"
                    )
                    orig = bank.prompt(bank.rows[x["row"]]["variants"][x["view"]])
                    serve.check_prompt(plan.target, orig)
                    result = issue(unit, q)
                    if result.trail.rgb != unit._line.source.hash:
                        raise ArithmeticError("Wrong source")
                    rec = dict(
                        index=x["batch"],
                        view=x["view"],
                        lang=lang,
                        method=method,
                        **score(x, result, ref),
                    )
                    ledger.append(rec)
                    records[x["batch"]] = rec
            if tally[lang] <= 2:
                reverse[method] += reversed_check(reader, method, article, records)
        if sum(tally.values()) % 20 == 0:
            print(
                "pages",
                sum(tally.values()),
                round(machine.now() - start, 2),
                flush=True,
            )
    if sum(tally.values()) != 210 or len(kept) != 32:
        raise ValueError("Incomplete panel")
    report = {}
    for m in ("plane", "split"):
        entries = [x for x in ledger if x["method"] == m]
        if sorted(e["index"] for e in entries) != list(range(1260)):
            raise ValueError("Incomplete set")
        report[m] = summary(entries)
    return (
        dict(
            **report,
            scans=clocks,
            articles=tally,
            reverse=reverse,
            edited=edited,
            wall_s=machine.now() - start,
        ),
        ledger,
        kept,
    )


def timed_pass(method, reader, cases):
    held = []
    opening_time = initial = 0
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    before = machine.sample(0)
    start = machine.now()
    for article in cases:
        t0 = machine.now()
        with opening(method, reader, article.page) as unit:
            opening_time += machine.now() - t0
            for i, (q, x, _) in enumerate(article.items):
                reply = issue(unit, q, article.page if method == "fresh" else None)
                held.append((x["batch"], reply.turn.result.answer, reply.trail))
                if i == 0:
                    initial += machine.now() - t0
    seconds = machine.now() - start
    after = machine.sample(0)
    peak = torch.cuda.max_memory_allocated()
    return dict(
        n=len(held),
        seconds=seconds,
        opening_s=opening_time,
        through_first_s=initial,
        remaining_s=seconds - initial,
        decision_count=sum(len(a.feedback) for _, a, _ in held),
        sha256=digest([(i, a.record(), t.digest) for i, a, t in held]),
        resident=resident,
        peak=peak,
        board=[before, after],
        joules=machine.consumed(before, after),
    )


def timed(reader, cases):
    if len(cases) != 32:
        raise ValueError("Timing count")
    warm_cases = [next(v for v in cases if v.lang == k) for k in LANGS[:2]]
    warm = {m: timed_pass(m, reader, warm_cases) for m in METHODS}
    runs = defaultdict(list)
    for i in range(4):
        for m in METHODS if i % 2 == 0 else METHODS[::-1]:
            result = timed_pass(m, reader, cases)
            print(i, m, round(result["seconds"], 2), flush=True)
            runs[m].append(result)
    med = {}
    for m in METHODS:
        if any(b["n"] != 128 for b in runs[m]):
            raise ArithmeticError("Missing timing observation")
        med[m] = dict(
            repeatable=len({r["sha256"] for r in runs[m]}) == 1,
            **{
                k: median(r[k] for r in runs[m])
                if all(r[k] is not None for r in runs[m])
                else None
                for k in (
                    "seconds",
                    "opening_s",
                    "through_first_s",
                    "remaining_s",
                    "joules",
                )
            },
        )
    return dict(warm=warm, runs=runs, summary=med)


def decision(compare, timing):
    med = timing["summary"]
    runs = timing["runs"]
    clock = med["fresh"]["seconds"]
    base = med["fresh"]["repeatable"]
    same = runs["plane"][0]["sha256"] == runs["fresh"][0]["sha256"]
    exact = compare["plane"]["identical"] == compare["plane"]["same_map"] == 1260
    plane = base and exact and same and med["plane"]["repeatable"]
    split = (
        plane and compare["split"]["identical"] == 1260 and med["split"]["repeatable"]
    )
    return dict(
        plane_identical=plane,
        split_discrete=split,
        recommend={
            k: ok and med[k]["seconds"] < clock
            for k, ok in (("plane", plane), ("split", split))
        },
    )


def run(package, interface, application, rule):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    tick = study.start("independent_reading", budget=20)
    c.check(E / "protocol.md", rule)
    access = c.read(c.BASE / "reader-access/page.json", application)
    if (
        access["model"] != "page"
        or access["acceleration"] != "replay"
        or not access["samples"]
    ):
        raise ValueError("Reader access check failed")
    meta, seal = prior(package, interface)
    dest = E / "result.json"
    if dest.exists():
        raise FileExistsError(dest)
    pins = c.pins(
        [
            R / "compare.py",
            "equisymbol/on_page.py",
            "equisymbol/reading.py",
            E / "protocol.md",
            "models/glyph-stream/follow-ink/fit.json",
            "research/visual_dialogue/responses.py",
            *[
                study.R / (k + ".py")
                for k in ("project", "serve", "machine", "study", "closure")
            ],
            *[
                M / (k + ".py")
                for k in (
                    "lookback",
                    "flow",
                    "session",
                    "live_layer",
                    "page_path",
                    "ink",
                    "reading",
                    "photograph",
                    "intake",
                    "mixed",
                    "print_page",
                    "prompt",
                    "response",
                    "perception",
                    "public",
                    "fitted_page",
                    "network",
                    "surface",
                )
            ],
        ]
    )
    with project.Bank(seal["projection"], "panel") as bank:
        start = perf_counter()
        with api.open_reader(device="0", model="page", replay=True) as reader:
            load_time = machine.now() - start
            if reader.model.about["adapter"] != meta["weight"]:
                raise ArithmeticError("Different adapter")
            check, records, examples = compare(bank, meta["runs"]["write"], reader)
            peak = torch.cuda.max_memory_allocated()
            timing = timed(reader, examples)
    peak = max(
        [peak]
        + [r["peak"] for runs in timing["runs"].values() for r in runs]
        + [r["peak"] for r in timing["warm"].values()]
    )
    if peak > 19 << 30:
        raise MemoryError("Peak device limit exceeded")
    c.verify(pins)
    result = dict(
        bindings=pins,
        update_sha256=meta["weight"],
        individual=package,
        interface=interface,
        application=application,
        load_s=load_time,
        peak=peak,
        check=check,
        timing=timing,
        decision=decision(check, timing),
        files=c.rows(E / "comparisons.jsonl.gz", records),
        cost=c.cost(tick),
    )
    c.save(dest, result)
    print("done", result["decision"], c.sha(dest), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
