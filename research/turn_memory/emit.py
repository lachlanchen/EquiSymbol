"""A closed whole-conversation pass for each prespecified reader.

Inputs have no answers, attention labels or output types. One local
weight set is restored at a time. A request gets a separate physical
stream even if a source or answer repeats.
"""

import sys
from collections import Counter
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
import torch

from equisymbol import turn_reader as live
from equisymbol.visual_dialogue import ink
from research.reading_windows import emit as old
from research.reading_reflow import study as earlier

from . import study as s, census, course, learning as l
from .study import c

CAMERA = "8e00b76243dcf82e1acde10b897dd777b7306615910228188413741f3cf851be"
VIEWS = ("clean", "typed", "substitute", "archive")
CONTROLS = ("reverse", "neutral", "cleared")
POLICIES = (*s.ARMS, "joint")
ARCHIVE = census.d.PRIVATE / "inputs.zip"


def methods(arm):
    if arm not in POLICIES:
        raise ValueError("Unknown reader")
    if arm == "joint":
        return ("clean", "archive")
    if arm == "motion":
        return VIEWS + CONTROLS
    return VIEWS


def bindings():
    return [
        *l.dependencies(),
        *old.inputs(),
        s.R / "emit.py",
        s.E / "turn_reader.py",
        s.E / "page_reflow.py",
        "tests/test_turn_reader.py",
        s.path("preflight"),
        *[s.path(k) for k in s.ARMS],
        earlier.path("region"),
        earlier.R / "study.py",
        census.d.PUBLIC,
        ARCHIVE,
    ]


def model_inputs(pin, pins):
    cfg = s.read("course", pin)
    assert cfg["verified"] and cfg["lock"] == course.LOCK
    camera = earlier.read("region", CAMERA)
    assert (
        earlier.file(camera, "region.safetensors") == earlier.W / "region.safetensors"
    )
    capture = s.read("census", course.LOCK)
    files = {
        s.file(capture, k): capture["files"][k] for k in (census.SOURCE, census.MEDIA)
    }
    parts = {}
    for j, (name, h) in enumerate(zip(s.ARMS, pins, strict=True)):
        d = s.read(name, h)
        assert d["previous"] == list(pins[:j]) and d["verified"] and d["course"] == pin
        if not j:
            pre = d["pin"]
        assert pre == d["pin"]
        k = name + ".safetensors"
        files[s.file(d, k)] = d["files"][k]
        parts[name] = d["files"][k]
    assert s.read("preflight", pre)["verified"]
    common = dict(
        joint=l.RELEASE, camera=camera["final"], bank=[x["sha256"] for x in cfg["bank"]]
    )
    files.update({Path(p): h for p, h in cfg["files"].items() if p.endswith(".eqg")})
    files[earlier.W / "region.safetensors"] = camera["final"]
    files[s.path("course")] = pin
    refs = {name: dict(state=parts.get(name), **common) for name in POLICIES}
    return refs, {str(k): v for k, v in files.items()}


def cases(mode):
    book = s.read("census", course.LOCK)
    rows = list(s.rows(book, census.SOURCE))
    assert len(rows) == 500
    if mode == "archive":
        lookup = {census.d.address(r["id"]): r for r in rows}
        previous, src = census.d.panel(s.PARTIAL)
        with ZipFile(src) as archive:

            def read(key):
                raw = archive.read(key + ".png")
                assert ink.visual_hash(ink.photo(raw)) == key
                return raw

            for x in previous:
                row = lookup[x["id"]]
                assert row["prior"]
                yield (
                    row,
                    row["index"],
                    read(x["page"]),
                    [read(a["question"]) for a in x["questions"]],
                )
        return
    with ZipFile(s.file(book, census.MEDIA)) as archive:
        for j, r in enumerate(rows):
            assert r["index"] == j
            donor = r["donor"] if mode == "substitute" else j
            x = rows[donor]
            assert x["domain"] == r["domain"] and (donor != j) == (mode == "substitute")
            if mode == "typed":
                raw = census.ink(x["story"])
            elif x["capture"] is None:
                raw = None
            else:
                raw = archive.read(str(donor) + ".png")
                assert c.digest(raw) == x["capture"]
            yield r, donor, raw, [census.ink(q["question"]) for q in r["questions"]]


class Payloads:
    def __init__(self, archive):
        self.seen = set()
        self.size = 0
        self.archive = archive

    def __call__(self, content):
        name = c.digest(content)
        if name not in self.seen:
            self.archive.writestr(
                ZipInfo(name), content, compress_type=ZIP_DEFLATED, compresslevel=1
            )
            self.seen.add(name)
            self.size += len(content)
        return name


def sync():
    torch.cuda.synchronize()


def opened(model, mode, paper):
    sync()
    t = perf_counter()
    reason = None
    session = None
    if paper is None:
        reason = "printer"
    else:
        try:
            session = model.open(paper, control=mode if mode in CONTROLS else "live")
        except ValueError as e:
            reason = "source/" + str(e)
    sync()
    return session, reason, perf_counter() - t


def issue(reader, query):
    sync()
    t = perf_counter()
    try:
        step = reader.ask(query)
        output, display = step.output.packets()
    except ValueError as e:
        # A failed read or physical serialization cannot seed the next answer.
        reader.reset()
        sync()
        return None, None, None, perf_counter() - t, "query/" + str(e)
    sync()
    return step, output, display, perf_counter() - t, None


def warmup(net):
    book = s.read("census", course.LOCK)
    printer = census.printing.Print("en")
    for x in s.rows(book, census.FIT):
        p = census.ink(x["story"])
        if not printer.supports(p):
            continue
        page = census.printing.encode(printer.print(p)[0], "clean")
        session, err, a = opened(net, "clean", page)
        assert not err
        first = []
        for q in x["questions"][:2]:
            st, r, v, b, miss = issue(session, census.ink(q["input_text"]))
            assert miss is None and (st is not None)
            first.append(
                dict(
                    original=c.digest(r.payload), display=c.digest(v.payload), elapsed=b
                )
            )
        assert len(first) == 2
        return dict(key=c.digest(x["id"]), page=c.digest(page), capture=a, turns=first)
    raise ValueError("No training photograph")


def record(step, r, v, save):
    answer = step.output
    item = dict(
        kind="quote" if answer.word is None else "bank",
        word=answer.word,
        start=answer.left,
        stop=answer.right,
        boxes=answer.boxes,
        original=save(r.payload),
        display=save(v.payload),
        text=None if v.unidentified else "".join(v.characters),
        unreadable=len(v.unidentified),
        symbols=len(v.addresses),
        length=len(v.ink),
        question=step.question,
        context=step.combined,
        history=step.previous,
        ordinal=step.turns,
        probability=answer.probability,
        bank_mass=answer.bank_mass,
    )
    if step.probability is not None:
        matrix = np.stack((step.probability, step.shift)).astype("<f8")
        item["trace"] = save(matrix.tobytes())
        item["views"] = [
            (save(h.astype("<f4").tobytes()), save(a.astype("<f4").tobytes()))
            for h, a in step.views
        ]
    else:
        item["views"] = step.views
    return item


def streams(model, mode, save, profile):
    index = 0
    pages = []
    elapsed = []
    counts = Counter()
    for idx, (row, source, paper, queries) in enumerate(cases(mode)):
        session, failure, a = opened(model, mode, paper)
        pages.append(a)
        n = None if session is None else session.page.n
        observed = None
        for turn, q in enumerate(queries):
            item = {}
            b = 0.0
            status = failure
            if session is not None:
                step, raw, display, b, status = issue(session, q)
                if step is not None:
                    item = record(step, raw, display, save)
                    if step.observation.photographed:
                        field = step.observation.original
                        code = np.column_stack(
                            (field.boxes, field.choices, np.zeros(n, dtype="i4"))
                        ).astype("<i4")
                        code[list(session.page.extra), 5] = 1
                        h = save(code.tobytes())
                        assert observed is None or h == observed
                        observed = h
                    else:
                        assert mode == "typed"
            if status is not None:
                counts["failure"] += 1
            else:
                counts[item["kind"]] += 1
                counts["unreadable"] += int(item["text"] is None)
            elapsed.append(b)
            yield dict(
                index=row["index"],
                domain=row["domain"],
                prior=row["prior"],
                source=source,
                turn=turn,
                media=c.digest(paper) if paper is not None else None,
                query=c.digest(q),
                n=n,
                optical=observed,
                mode=mode,
                capture=a if not turn else 0.0,
                elapsed=b,
                failure=status,
                **item,
            )
            index += 1
        if not (idx + 1) % 50:
            print(
                model.mode,
                mode,
                idx + 1,
                index,
                sum(counts[k] for k in ("quote", "bank")),
                round(sum(pages) + sum(elapsed), 2),
                flush=True,
            )
    assert index == (400 if mode == "archive" else 7983)
    clean = [v for v in elapsed if v]
    assert clean
    profile[mode] = dict(
        counts=counts,
        total=index,
        pages=len(pages),
        capture=sum(pages),
        turns=sum(elapsed),
        attempts=len(clean),
        median=float(np.median(clean)),
        p95=float(np.percentile(clean, 95)),
        complete_clock=sum(pages) + sum(elapsed),
    )


def main(arm, pin, *pins):
    name = "read-" + arm
    t, b = s.begin(name, *bindings(), gpu=True)
    weights, add = model_inputs(pin, pins)
    c.verify(add)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meter = s.energy.energy()
    start = perf_counter()
    model = live.Reader.restore(
        device="cuda:0", graphs=True, root=s.W, arm=arm, **weights[arm]
    )
    sync()
    restore = perf_counter() - start
    first = warmup(model)
    target = s.W / name
    assert not target.exists()
    info = {}
    files = {}
    print(arm, "restored", restore, first["capture"], flush=True)
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp) / name
        root.mkdir()
        with ZipFile(root / "packets.zip", "x", allowZip64=True) as archive:
            save = Payloads(archive)
            for mode in methods(arm):
                k = mode + ".jsonl.gz"
                files[name + "/" + k] = c.rows(
                    root / k, streams(model, mode, save, info)
                )
        files[name + "/packets.zip"] = c.sha(root / "packets.zip")
        size = sum(x.stat().st_size for x in root.iterdir())
        assert sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file()) < 29 << 30
        root.rename(target)
    sync()
    s.finish(
        name,
        t,
        b | add,
        board=meter,
        arm=arm,
        course=pin,
        parents=list(pins),
        weights=weights[arm],
        load=restore,
        graphs=len(model.system.attention.buffers),
        first=first,
        files=files,
        profile=info,
        unique=len(save.seen),
        raw=save.size,
        bytes=size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
