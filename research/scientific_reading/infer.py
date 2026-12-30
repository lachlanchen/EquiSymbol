"""Find passages and issue all single-field queries before the first evidence join."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from equisymbol import article, turn_reader as reader
from equisymbol import shared_turns as shared
from research.turn_memory import emit as page
from research.visual_reading import reserve as printing
from research.shared_turns import study as bilingual
from research.marked_evidence import study as cited
from . import study as s, prepare, papers, train
from .study import c

COHORTS = (
    ("cited", cited, "preferred"),
    ("english", s.previous, "choice"),
    ("bilingual", bilingual, "application"),
)


def stem(mode):
    assert mode in s.MEDIA
    return "read-" + mode


def dependencies():
    return [
        *prepare.bindings(),
        s.NATIVE,
        s.R / "infer.py",
        "tests/test_paper_routes.py",
        "research/visual_reading/reserve.py",
        "research/answer_transfer/printer.py",
        printing.Print("en").path,
        "equisymbol/turn_reader.py",
        "equisymbol/shared_turns.py",
        "equisymbol/page_reflow.py",
        "equisymbol/window_system.py",
        "equisymbol/uncertain_page.py",
        "equisymbol/page_flow.py",
        s.previous.R / "emit.py",
        "equisymbol/visual_dialogue/ink.py",
        *[x.R / "study.py" for task, x, field in COHORTS],
        *[v for task, x, field in COHORTS for v in (x.path("check"), x.path("result"))],
        s.path("prepare"),
        s.path("roster"),
        *[s.path(m) for m in s.TREATMENTS],
    ]


def select(audits):
    verdict = []
    chosen = None
    for (label, x, field), pin in zip(COHORTS, audits, strict=True):
        check = x.read("check", pin)
        assert check["verified"]
        result = x.read("result", check["result"])
        name = result["decision"][field]
        verdict.append(name)
        if name and chosen is None:
            chosen = (label, name, x)
    if chosen is None:
        chosen = ("diagnostic", "words", s.previous)
    return verdict, chosen


def restore(audits, release, *, device, graphs):
    verdict, (task, name, x) = select(audits)
    extra = {}
    if task == "diagnostic":
        assert release == "diagnostic"
        check = s.previous.read("check", audits[1])
        grade = s.previous.read("result", check["result"])
        seal = s.previous.read("seal", grade["seal"])
        spec = seal["weights"]["words"]
        extra = c.pins([x.path("seal")])
        state = reader.Reader.restore(
            device=device, graphs=graphs, root=x.W, arm="words", **spec
        )
    else:
        r = x.read("release", release)
        assert (
            r["verified"]
            and r["check"] == audits[[k for k, _, _ in COHORTS].index(task)]
        )
        assert r["task"] == task and r["arm"] == name
        root = x.W / name if task == "cited" else x.W
        runtime = shared if task == "bilingual" else reader
        manifest = c.check(root / runtime.MANIFEST, r["reader"])
        cfg = c.read(manifest, r["reader"])
        spec = cfg["reader" if task == "bilingual" else "weights"]
        assert spec["state"] == r["read_weights"]
        extra = c.pins([x.path("release"), manifest])
        state = runtime.Reader.load(
            sha256=r["reader"], device=device, graphs=graphs, root=root
        )
    assert len(state.words) == 8
    return (
        state,
        dict(task=task, arm=name, weights=spec, selection=verdict, release=release),
        extra,
    )


def models(pins):
    init = None
    rankers = {"bm25": None}
    for i, (name, pin) in enumerate(zip(s.TREATMENTS, pins, strict=True)):
        d = s.read(name, pin)
        if i == 0:
            init = d["prepare"]
        assert d["verified"] and d["prepare"] == init and d["prior"] == list(pins[:i])
        k = train.filename(name)
        rankers[name] = article.decode(
            s.file(d, k), d["files"][k], dual=name != "match"
        )
    cfg = s.read("prepare", init)
    return rankers, cfg["roster"]


def render(field, picture, press):
    if not picture:
        return article.visual.paint(field)
    if not press.supports(field):
        return None
    return printing.encode(press.print(field)[0], "clean")


def observe(raw, net, picture, press, save, limit, clock):
    item = dict(marks=len(raw), failure=None)
    start = perf_counter()
    page = render(raw, picture, press) if 1 <= len(raw) <= limit else None
    stamp = perf_counter()
    clock["typeset"] += stamp - start
    if page is None:
        return None, item | dict(
            failure="print" if 1 <= len(raw) <= limit else "length"
        )
    try:
        field = article.capture(page, camera=net, limit=256 if limit == 256 else 4096)
    except ValueError as exc:
        field = None
        item["failure"] = "capture/" + str(exc)
    torch.cuda.synchronize()
    clock["capture"] += perf_counter() - stamp
    if picture:
        item["png"] = save(page)
    if field is not None:
        assert (field.cuts is not None) == picture
        item["n"] = len(field.visual)
        item["ink"] = article.visual.stamp(field.visual)
        if picture:
            item["cuts"] = save(field.cuts.tobytes())
    return field, item


def ask(net, doc, card, query, save):
    torch.cuda.synchronize()
    start = perf_counter()
    status = None
    try:
        step = doc.read(net, card, query)
        a, v = step.output.packets()
    except ValueError as exc:
        status = "call/" + str(exc)
    torch.cuda.synchronize()
    duration = perf_counter() - start
    item = dict(slot=card.location, parent=card.field, error=status, seconds=duration)
    if status is not None:
        return item
    r = step.output
    source = doc.sources[card.location]
    origin = step.observation.original
    assert len(origin) == len(source.visual)
    assert step.question == len(query.visual)
    assert origin.stream(0, len(origin), proposed=True).strip_labels() == source.visual
    if source.cuts is not None:
        assert np.array_equal(origin.boxes, source.cuts[:, :4]) and np.array_equal(
            origin.choices, source.cuts[:, 4]
        )
    return item | dict(
        kind="quote" if r.word is None else "bank",
        word=r.word,
        start=r.left,
        stop=r.right,
        boxes=r.boxes,
        original=save(a.payload),
        display=save(v.payload),
        text=None if v.unidentified else "".join(v.characters),
        unreadable=len(v.unidentified),
        length=len(v.ink),
        symbols=len(v.addresses),
        probability=r.probability,
        bank_mass=r.bank_mass,
    )


def rotated(lookup):
    # Rotation is measured on distinct available physical questions only.
    return [
        None
        if x is None
        else next(
            (
                j
                for d in range(1, len(lookup))
                if lookup[j := (i + d) % len(lookup)] is not None and lookup[j] != x
            ),
            None,
        )
        for i, x in enumerate(lookup)
    ]


def evaluate(source, net, models, picture, press, save, clock):
    metadata = []
    readings = []
    labels = []
    for f, a, v in source["locations"]:
        obs, info = observe(v, net, picture, press, save, 2048, clock)
        metadata.append(info | dict(parent=f, offset=a))
        readings.append(obs)
        labels.append(f)
    start = perf_counter()
    doc = article.Document(labels, readings)
    clock["document"] += perf_counter() - start
    cases = []
    for q in source["questions"]:
        query, item = observe(q["body"], net, picture, press, save, 256, clock)
        start = perf_counter()
        x = doc.features(query)
        clock["query"] += perf_counter() - start
        calls = {}
        scores = {}
        top = {}
        for name, model in models.items():
            start = perf_counter()
            vec = article.classify(model, *x)
            best = doc.choose(vec) if query is not None else ()
            clock[name] += perf_counter() - start
            scores[name] = save(vec.astype("<f4").tobytes())
            top[name] = [asdict(m) for m in best]
            if not best or str(best[0].location) in calls:
                continue
            calls[str(best[0].location)] = ask(net, doc, best[0], query, save)
        cases.append(
            dict(
                key=q["key"],
                at=q["at"],
                query=item,
                scores=scores,
                rank=top,
                calls=calls,
            )
        )
    for i, other in enumerate(rotated([z["query"].get("ink") for z in cases])):
        cases[i]["other"] = other
    return dict(
        id=source["id"], fields=source["fields"], regions=metadata, queries=cases
    )


def run(net, models, roster, mode, save, report):
    cfg = s.read("roster", roster)
    press = printing.Print("en")
    clock = Counter()
    rank_time = Counter()
    counts = Counter()
    missing = Counter()
    start = perf_counter()
    for i, x in enumerate(s.rows(cfg, papers.path("dev"))):
        item = evaluate(x, net, models, mode == "camera", press, save, clock)
        for d in item["regions"]:
            counts["locations"] += 1
            if d["failure"]:
                missing["locations/" + d["failure"]] += 1
            counts["marks"] += d["marks"]
            counts["observed_marks"] += d.get("n", 0)
        counts["articles"] += 1
        for q in item["queries"]:
            counts["questions"] += 1
            counts["no_rotation"] += int(q["other"] is None)
            if q["query"]["failure"]:
                missing["queries/" + q["query"]["failure"]] += 1
            for k, items in q["rank"].items():
                if not items:
                    continue
                counts["assigned"] += 1
                rank_time[k] += q["calls"][str(items[0]["location"])]["seconds"]
            for r in q["calls"].values():
                counts["asked"] += 1
                if r["error"]:
                    missing["answers/" + r["error"]] += 1
                if counts["asked"] == 1:
                    report["first_call"] = r["seconds"]
                clock["answers"] += r["seconds"]
        if i == 0:
            report["first_doc"] = perf_counter() - start
        if i % 10 == 0:
            print(
                mode,
                i,
                counts["questions"],
                counts["asked"],
                round(perf_counter() - start, 2),
                flush=True,
            )
        yield item
    assert counts["questions"] == cfg["counts"]["dev"]["questions"]
    report.update(
        tally=counts,
        failures=missing,
        clock=clock,
        answers_by_arm=rank_time,
        seconds=perf_counter() - start,
    )


def main(mode, *args):
    assert __debug__ and len(args) == 8
    pins = args[:4]
    audits = args[4:7]
    release = args[7]
    stage = stem(mode)
    t, b = s.begin(stage, *dependencies(), gpu=True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    meter = s.energy.energy()
    start = perf_counter()
    net, reader_info, extra = restore(audits, release, device="cuda:0", graphs=True)
    torch.cuda.synchronize()
    duration = perf_counter() - start
    start = perf_counter()
    rankers, roster = models(pins)
    cost = perf_counter() - start
    out = s.W / stage
    assert not out.exists()
    with TemporaryDirectory(dir=s.W) as path:
        base = Path(path) / stage
        base.mkdir()
        profile = {}
        with ZipFile(base / "archive.zip", "x", allowZip64=True) as archive:
            save = page.Payloads(archive)
            records = c.rows(
                base / "index.jsonl.gz", run(net, rankers, roster, mode, save, profile)
            )
        files = {
            stage + "/index.jsonl.gz": records,
            stage + "/archive.zip": c.sha(base / "archive.zip"),
        }
        space = sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file())
        assert space < 25 << 30
        base.rename(out)
    s.finish(
        stage,
        t,
        b | extra,
        board=meter,
        system=reader_info,
        mode=mode,
        models=list(pins),
        audits=list(audits),
        load=duration,
        ranker_load=cost,
        profile=profile,
        roster=roster,
        files=files,
        entries=len(save.seen),
        payload=save.size,
        space=space,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
