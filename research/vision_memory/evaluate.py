"""Assess physical preservation and timing of two visual-feature treatments."""

from collections import Counter
from pathlib import Path
from statistics import median
import sys

import cv2
import torch
from PIL import Image

from equisymbol import on_page, reading as api, vision_memory as vm
from equisymbol.visual_dialogue import ink, mixed
from radial.stream_folio import Glyph
from research.follow_ink import machine as m, project, serve, study
from research.follow_ink.study import c
from research.independent_reading import compare as old

E = c.BASE / "vision-memory"
ROOT = Path("research/vision_memory")
METHODS = ("prepared", "together", "separate")


def inputs(pin, protocol):
    ref = c.read(old.E / "result.json", pin)
    c.verify(ref["bindings"])
    c.check(E / "protocol.md", protocol)
    if not ref["decision"]["plane_identical"]:
        raise ValueError("Prepared method unverified")
    meta, seal = old.prior(ref["individual"], ref["interface"])
    old.c.check(c.BASE / "reader-access" / "page.json", ref["application"])
    from transformers.models.qwen3_vl import modeling_qwen3_vl

    deps = c.pins(
        [
            *ref["bindings"],
            E / "protocol.md",
            ROOT / "evaluate.py",
            old.E / "result.json",
            old.R / "compare.py",
            "equisymbol/vision_memory.py",
        ]
    )
    return meta, seal, deps, c.sha(modeling_qwen3_vl.__file__)


def direct(encoded, reference):
    pairs = []
    for stage, seq in (("top", 0), ("residual", 1)):
        for i, (a, b) in enumerate(zip(encoded[seq], reference[seq], strict=True)):
            if a.dtype != b.dtype or a.shape != b.shape:
                raise ArithmeticError("Changed feature format")
            pairs.append(
                dict(
                    stage=stage,
                    index=i,
                    elements=a.numel(),
                    changed=int((a != b).sum()),
                    max_abs=float((a.float() - b.float()).abs().max()),
                )
            )
    if not pairs:
        raise ValueError("No pictures")
    return pairs


def article(reader, doc, rows):
    page, scan = old.sample(reader, project.picture_page(doc, False))
    clocks = Counter(page_s=scan)
    lang = rows[0][0]["lang"]
    questions = {}
    items = []
    for x, subject, reference in rows:
        typed = x["view"] == "typed"
        key = x["row"], typed
        if key not in questions:
            q = subject["questions"][x["row"] % 2]
            if q["id"] != x["id"]:
                raise ValueError("Changed question")
            if typed:
                questions[key] = reader.ingest(q["ask"])
            else:
                questions[key], t = old.sample(
                    reader, project.picture_question(subject, q, False)
                )
                clocks["question_s"] += t
        items.append((questions[key], x, reference))
    return old.Article(page, items, lang), clocks


def edited(reader, doc, method):
    page = doc.page
    first = page.glyphs.cells[0]
    mark = Glyph.from_image(
        Image.new("RGB", (first.width, first.height), (193, 31, 115))
    )
    change = page.replace(0, mark)
    a, b = ink.visual_hash(page.picture()), ink.visual_hash(change.picture())
    q = next(q for q, x, _ in doc.items if x["view"] == "typed")
    with vm.opened(reader, page, policy=method) as orig:
        x = old.key(old.issue(orig, q))
        with vm.opened(reader, change, policy=method) as changed:
            y = old.key(old.issue(changed, q))
            if changed.usage()["pages"] != 1 or not changed.usage()["retained"]:
                raise ArithmeticError("Stale page")
        z = old.key(old.issue(orig, q))
        if orig.usage()["hits"] != 1:
            raise ArithmeticError("Original memory lost")
    if a == b or x["source"] != a or y["source"] != b or x != z:
        raise ValueError("Edit crossed original scope")
    return dict(before=x, after=y, again=z)


def examples(bank, reader, meta):
    counts = Counter()
    scan = Counter()
    keep = []
    ledger = []
    probe = []
    changes = {}
    reverse = Counter()
    usage = {k: Counter() for k in METHODS[1:]}
    start = m.now()
    for doc, rows in old.articles(bank, meta):
        current, spent = article(reader, doc, rows)
        counts[current.lang] += 1
        scan.update(spent)
        within = counts[current.lang]
        if within <= 16:
            both = sorted(
                (z for z in current.items if z[1]["view"] != "exchanged"),
                key=lambda z: (z[1]["row"], z[1]["view"]),
            )
            if len(both) != 4 or sum(x["view"] == "typed" for _, x, _ in both) != 2:
                raise ValueError("Missing timing panel")
            keep.append(old.Article(current.page, both, current.lang))
        for name in METHODS[1:]:
            history = {}
            if name not in changes:
                changes[name] = edited(reader, current, name)
            with vm.opened(reader, current.page, policy=name) as view:
                if within <= 2 and name == "separate":
                    view._line.features.diagnostic = lambda x, y: probe.append(
                        direct(x, y)
                    )
                for q, rec, ref in current.items:
                    req = mixed.plan(
                        reader.model.proc, q, source=view._line.source, mode="auto"
                    )
                    serve.check_prompt(
                        req.target,
                        bank.prompt(bank.rows[rec["row"]]["variants"][rec["view"]]),
                    )
                    result = old.issue(view, q)
                    if result.trail.rgb != view._line.source.hash:
                        raise ValueError("Wrong source")
                    trial = dict(
                        index=rec["batch"],
                        view=rec["view"],
                        lang=current.lang,
                        method=name,
                        **old.score(rec, result, ref),
                    )
                    ledger.append(trial)
                    history[rec["batch"]] = old.key(result)
                status = view.usage()
                usage[name].update(status)
            if within <= 2:
                with vm.opened(reader, current.page, policy=name) as replay:
                    for q, x, _ in reversed(current.items):
                        if old.key(old.issue(replay, q)) != history[x["batch"]]:
                            raise ValueError("Question-order effect")
                        reverse[name] += 1
        if sum(counts.values()) % 20 == 0:
            print("pages", sum(counts.values()), round(m.now() - start, 2), flush=True)
    summary = {}
    if len(keep) != 32 or sum(counts.values()) != 210 or not probe:
        raise ValueError("Incomplete panel")
    for name in METHODS[1:]:
        entries = [r for r in ledger if r["method"] == name]
        if (
            sorted(r["index"] for r in entries) != list(range(1260))
            or usage[name]["calls"] != 1260
        ):
            raise ArithmeticError("Missing calls")
        summary[name] = old.summary(entries)
    return (
        keep,
        ledger,
        dict(
            usage=usage,
            probe=probe,
            reverse=reverse,
            changes=changes,
            summary=summary,
            pages=counts,
            scan=scan,
            wall_s=m.now() - start,
        ),
    )


def duration(reader, cases, method):
    held = []
    usage = Counter()
    prepare = first = peak_features = 0
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = m.sample(0)
    begin = m.now()
    for item in cases:
        t = m.now()
        handle = (
            on_page.opened(reader, item.page)
            if method == "prepared"
            else vm.opened(reader, item.page, policy=method)
        )
        with handle as view:
            prepare += m.now() - t
            for j, (q, x, _) in enumerate(item.items):
                reply = old.issue(view, q)
                held.append((x["batch"], reply.turn.result.answer, reply.trail))
                if not j:
                    first += m.now() - t
            if method == "prepared":
                usage.update(
                    calls=len(item.items),
                    pages=len(item.items),
                    hits=0,
                    questions=sum(x["view"] != "typed" for _, x, _ in item.items),
                )
            else:
                rec = view.usage()
                peak_features = max(peak_features, rec.pop("retained"))
                usage.update(rec)
    seconds = m.now() - begin
    stop = m.sample(0)
    if len(held) != usage["calls"] or usage["calls"] != usage["hits"] + usage["pages"]:
        raise ValueError("Incomplete visual work")
    return dict(
        n=len(held),
        usage=usage,
        retained=peak_features,
        seconds=seconds,
        opening_s=prepare,
        through_first_s=first,
        remaining_s=seconds - first,
        resident=resident,
        peak=torch.cuda.max_memory_allocated(),
        board=[start, stop],
        joules=m.consumed(start, stop),
        sha256=old.digest([(i, a.record(), t.digest) for i, a, t in held]),
    )


def measure(reader, cases, panel):
    n = sum(len(row.items) for row in cases)
    if len(cases) != 32 or n != {"mixed": 128, "typed": 64}[panel]:
        raise ArithmeticError("Changed timing panel")
    warm = [next(a for a in cases if a.lang == k) for k in old.LANGS[:2]]
    pilots = {key: duration(reader, warm, key) for key in METHODS}
    actual = {key: [] for key in METHODS}
    for index in range(4):
        for key in METHODS if index % 2 == 0 else METHODS[::-1]:
            trial = duration(reader, cases, key)
            print(panel, index, key, round(trial["seconds"], 3), flush=True)
            actual[key].append(trial)
    summary = {}
    for key, results in actual.items():
        if {r["n"] for r in results} != {n} or any(
            r["usage"] != results[0]["usage"] for r in results
        ):
            raise ArithmeticError("Request counts differ")
        same = len({r["sha256"] for r in results}) == 1
        summary[key] = dict(
            same=same,
            usage=results[0]["usage"],
            match=same and results[0]["sha256"] == actual["prepared"][0]["sha256"],
            retained=max(r["retained"] for r in results),
            peak=max(r["peak"] for r in [pilots[key], *results]),
            **{
                k: median(r[k] for r in results)
                if all(r[k] is not None for r in results)
                else None
                for k in (
                    "seconds",
                    "through_first_s",
                    "remaining_s",
                    "opening_s",
                    "joules",
                )
            },
        )
    return dict(summary=summary, warm=pilots, runs=actual)


def decision(check, clocks):
    times = clocks["mixed"]["summary"]
    qualifies = {}
    for key in METHODS[1:]:
        counts = check["summary"][key]
        qualifies[key] = (
            counts["n"] == counts["identical"] == counts["same_map"] == 1260
            and all(
                table["summary"][k]["match"]
                for table in clocks.values()
                for k in (key, "prepared")
            )
            and times[key]["seconds"] < times["prepared"]["seconds"]
        )
    pick = min(
        (k for k, v in qualifies.items() if v),
        key=lambda k: times[k]["seconds"],
        default="prepared",
    )
    return dict(qualified=qualifies, selected=pick)


def run(pin, protocol):
    tick = study.start("vision_memory", budget=20)
    dest = E / "result.json"
    records = E / "comparison.jsonl.gz"
    if dest.exists() or records.exists():
        raise FileExistsError(dest)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    meta, original, deps, encoder = inputs(pin, protocol)
    with project.Bank(original["projection"], "panel") as bank:
        first = m.now()
        with api.open_reader(model="page", device="0", replay=True) as reader:
            load_s = m.now() - first
            if reader.model.about["adapter"] != meta["weight"]:
                raise ValueError("Unexpected weights")
            keep, ledger, check = examples(bank, reader, meta["runs"]["write"])
            peak = torch.cuda.max_memory_allocated()
            typed = [
                old.Article(
                    a.page, [x for x in a.items if x[1]["view"] == "typed"], a.lang
                )
                for a in keep
            ]
            clocks = {
                p: measure(reader, cases, p)
                for p, cases in (("mixed", keep), ("typed", typed))
            }
    peak = max(
        [peak] + [rec["peak"] for v in clocks.values() for rec in v["summary"].values()]
    )
    if peak > 19 << 30:
        raise MemoryError("GPU allocation")
    c.verify(deps)
    choice = decision(check, clocks)
    c.save(
        dest,
        dict(
            bindings=deps,
            source=pin,
            encoder=encoder,
            load_s=load_s,
            peak=peak,
            check=check,
            timing=clocks,
            decision=choice,
            files=c.rows(records, ledger),
            cost=c.cost(tick),
        ),
    )
    print(c.sha(dest), choice, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
