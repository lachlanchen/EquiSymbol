"""Time actual input ink to actual returned ink. Do not train or select a model."""

from __future__ import annotations

from base64 import b64encode
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns

import cv2
import numpy as np
import torch

from radial import stream_glance_cpu as native
from radial import stream_unlabelled_reader as base
from radial import stream_glance_reader as light
from radial import stream_visual_quotation as whole
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_edges import Edges
from radial.stream_folio import Folio
from radial.stream_shaping import Shaper
from radial.stream_token_marks import Pieces
from research import verify_stream_glance as audit
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

run = audit.run
OUT = run.extra.PUBLIC / "cost"
SCRIPT = "research/time_stream_glance.py"
CPU = ("pages", "shift", "wide", "native")
CASES = ("shift", "wide")
BOUND = [
    SCRIPT,
    "radial/quote_visual_page.py",
    "radial/stream_token_marks.py",
    "radial/glyph_input.py",
    "radial/quote_glance.py",
    *audit.BOUND,
]
EXAMPLES = {
    "solar": (
        "What passes between Earth and the Sun?",
        "In a solar eclipse, the Moon passes between Earth and the Sun.",
    ),
    "river": ("长江流入哪里？", "长江自西向东横贯中国大陆，最后流入东海。"),
}


def choose(release):
    grades = audit.grade
    info = read(grades.RESULT)
    assert sha(grades.RESULT) == release
    references = read(grades.primary.OUT)
    ledger = load_rows(grades.primary.LEDGER, references["ledger"])
    shift = load_rows(grades.LEDGER, info["evidence"])
    count = Counter()
    chosen = []
    _, joint = run.lexicon()
    raw = run.previous.inputs()
    for src, truth in zip(raw, ledger, strict=True):
        idx = src["index"]
        current = next(shift)
        assert current["index"] == truth["index"] == idx and current["section"] == "primary"
        if src["view"] != "mixed":
            continue
        lang = truth["lang"]
        if count[lang] == 32:
            continue
        q, p = run.previous.earlier.cases.case(joint, src)
        q, p = q.strip_labels(), p.strip_labels()
        marks = {k: v["sha256"] for k, v in current["arms"].items() if k in CPU}
        assert marks["pages"] == truth["arms"]["pages"]["sha256"]
        chosen.append((idx, lang, q, p, marks))
        count[lang] += 1
    assert count == {"zh": 32, "en": 32} and len(chosen) == 64
    assert all(
        first // 6 == second // 6 and first + 1 == second and p == doc
        for (first, _, _, p, _), (second, _, _, doc, _) in zip(chosen[::2], chosen[1::2], strict=True)
    )
    return chosen


def info(case):
    i, lang, q, p, _ = case
    return dict(
        index=i,
        lang=lang,
        question=q.fingerprint,
        passage=p.fingerprint,
        sizes=[len(q), len(p)],
        unique=len({native.key(g) for g in (*q.cells, *p.cells)}),
    )


def runtime(name, pins, device, binary=None):
    if name == "native":
        return native.Reader.load(pins["shift"], lib=binary)
    if name == "pages":
        return whole.load(run.PAGES, device=device)
    return light.Reader.load(name, pins[name], device=device, compiled=True)


def table_for(model, page):
    # One complete, unmodified page observed in isolation. The placeholder
    # repeats its first glyph. No real question or answer enters this cache.
    sample = [(page.take([0]), page)]
    cells, _, _ = base.table(sample)
    features = model.observe(sample)
    return {native.key(g): v for g, v in zip(cells, features.bank[1:].cpu().numpy().copy(), strict=True)}


def cached(model, q, p, memory):
    # Every cache key includes dimensions and all original bytes.
    cases = [(q, p)]
    pairs, ids, sizes = base.table(cases)
    unseen = [g for g in pairs if native.key(g) not in memory]
    if unseen:
        seen = table_for(model, Folio(tuple(unseen)))
    else:
        seen = {}
    bank = np.zeros((1 + len(pairs), 384), "f")
    for i, g in enumerate(pairs):
        k = native.key(g)
        bank[i + 1] = memory[k] if k in memory else seen[k]
    page = base.Page(
        torch.from_numpy(ids[None]),
        torch.from_numpy(base.positions(ids, len(q))[None]),
        None,
        torch.tensor([sizes]),
    )
    return base.Input(page, torch.from_numpy(bank))


def memory_for(arm, model, page):
    if arm == "pages":
        memo = table_for(model, page)
    else:
        memo = model.page(page)
    if arm in ("shift", "wide"):
        size = memo.size
    else:
        size = sum(len(k[2]) + v.nbytes for k, v in memo.items())
    return memo, size


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sweep(name, model, rows, mode, device, run_id):
    results = []
    page = None
    cached_values = None
    cache_size = 0
    uncached_ns = 0
    arm = name.split("/")[0]
    for idx, lang, q, p, marks in rows:
        if mode == "cache" and page is not p and page != p:
            before = perf_counter_ns()
            cached_values, bytes_ = memory_for(arm, model, p)
            uncached_ns += perf_counter_ns() - before
            cache_size = max(cache_size, bytes_)
            page = p
        sync(device)
        before = perf_counter_ns()
        if arm == "native":
            raw = model.select(q, p, cached_values)
            x = raw.start
            packet = raw.coordinate
            cells = raw.pictures
        else:
            batch = [(q, p)]
            if arm == "pages":
                view = (
                    model.observe(batch) if cached_values is None else cached(model, q, p, cached_values)
                )
            else:
                view = model.observe(batch, cached_values)
            y = model.choose(batch, view)[0]
            x = y.left
            packet = y.edges
            cells = y.visual
        sync(device)
        duration = perf_counter_ns() - before
        expected = marks["shift" if arm == "native" else arm]
        key, changed = Edges.receive(packet)
        assert not any(changed) and key.left == x and key.subset(p) == cells
        observed = cells.fingerprint
        results.append(
            dict(
                arm=arm,
                mode=mode,
                iteration=run_id,
                index=idx,
                language=lang,
                begin=x,
                count=len(cells),
                answer=observed,
                expected=expected,
                match=observed == expected,
                ns=duration,
                wire=sha256(packet).hexdigest(),
            )
        )
    return results, dict(cache_ns=uncached_ns, peak_visible_bytes=cache_size)


def summary(entries, arms, cycles):
    block = {}
    for name in arms:
        arm, mode = name.split("/")
        group = [v for v in entries if v["arm"] == arm and v["mode"] == mode]
        assert len(group) == 64 * 6
        totals = [sum(e["ns"] for e in group if e["iteration"] == i) for i in range(6)]
        main = [e for e in group if e["iteration"]]
        assert len(main) == 64 * 5
        assert all(
            len({x["wire"] for x in group if x["index"] == i}) == 1 for i in {v["index"] for v in group}
        )
        times = np.asarray([v["ns"] for v in main]) * 1e-6
        block[name] = dict(
            warmup_ns=totals[0],
            sweeps_ns=totals[1:],
            median_sweep_ns=median(totals[1:]),
            mean_ms_per_request=median(totals[1:]) / 64e6,
            p50_ms=float(np.median(times)),
            p95_ms=float(np.quantile(times, 0.95)),
            primary_image_matches=sum(v["match"] for v in group[:64]),
            restore_visible_ns=median(
                [e["cache_ns"] for e in cycles if e["arm"] == name and e["round"]]
            ),
            peak_visible_bytes=max(e["peak_visible_bytes"] for e in cycles if e["arm"] == name),
            per_language={
                lang: median(
                    sum(v["ns"] for v in main if v["iteration"] == i and v["language"] == lang)
                    for i in range(1, 6)
                )
                / 32e6
                for lang in ("en", "zh")
            },
        )
    for name, m in block.items():
        m["vs_pages"] = block["pages/" + name.split("/")[1]]["median_sweep_ns"] / m["median_sweep_ns"]
    return block


def execute(rows, pins, device, hardware, workdir):
    names = CPU if hardware == "cpu" else CPU[:-1]
    modes = ("plain", "cache") if hardware == "cpu" else ("plain",)
    order = [k + "/" + m for m in modes for k in names]
    restore = {}
    readers = {}
    for k in names:
        t = perf_counter()
        readers[k] = runtime(k, pins, device)
        sync(device)
        restore[k] = perf_counter() - t
    trials = []
    cycles = []
    for i in range(6):
        n = i % len(order)
        sequence = order[n:] + order[:n]
        if i % 2:
            sequence = sequence[::-1]
        for k in sequence:
            arm, mode = k.split("/")
            results, cache = sweep(k, readers[arm], rows, mode, device, i)
            cycles.append(dict(arm=k, round=i, **cache))
            trials.extend(results)
            print(hardware, i, k, "ns", sum(v["ns"] for v in results), flush=True)
    cost = summary(trials, order, cycles)
    trace = save_rows(workdir / "times.jsonl.gz", trials)
    return dict(ledger=trace, timing=cost, order=cycles, load_seconds=restore)


def cli(args, dest):
    record = dest.with_suffix(".cost")
    cmd = [
        "/usr/bin/time",
        "-f",
        "%e %U %S %M",
        "-o",
        str(record),
        sys.executable,
        "-m",
        *map(str, args),
        "--output",
        str(dest),
    ]
    started = perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, timeout=180, check=True)
    elapsed = perf_counter() - started
    wall, user, system, kib = map(float, record.read_text().split())
    assert json.loads(proc.stdout)
    picture = unpack((dest / "answer.html").read_bytes())
    edge = (dest / "answer.edge").read_bytes()
    slot, errors = Edges.receive(edge)
    assert not any(errors) and slot.pack() == edge
    return (
        dict(
            seconds=elapsed,
            clock=wall,
            cpu=user + system,
            peak_KiB=int(kib),
            left=slot.left,
            count=len(picture),
            answer=picture.fingerprint,
            edge=sha256(edge).hexdigest(),
            pictures=sha(dest / "answer.html"),
        ),
        picture,
        slot,
    )


def samples(rows, pins, root):
    # Use the same encoded ink for all cold commands. Track build and restore separately.
    examples = {}
    primer = {}
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        out = folder / "fast.so"
        t = perf_counter()
        check = native.build(out)
        compiled = dict(seconds=perf_counter() - t, sha256=check, bytes=out.stat().st_size)
        flags = ["--kernel", out, check]
        for idx, lang, q, p, marks in rows:
            if lang in primer:
                continue
            prefix = folder / lang
            prefix.mkdir()
            f = prefix / "q.html"
            g = prefix / "p.html"
            f.write_bytes(sheet(q))
            g.write_bytes(sheet(p))
            arm_results = {}
            for arm in CPU:
                command = (
                    ["radial.quote_visual_page", "--release", run.PRIMARY]
                    if arm == "pages"
                    else ["radial.quote_glance_cpu", "--fit", pins["shift"], *flags]
                    if arm == "native"
                    else ["radial.quote_glance", "--arm", arm, "--fit", pins[arm]]
                )
                suffix = "sheet" if arm == "native" else "stream"
                dest = prefix / arm
                result, visual, slot = cli(
                    command + ["--question-" + suffix, f, "--source-" + suffix, g], dest
                )
                assert slot.subset(p) == visual
                result.update(
                    same_as_frozen=marks["shift" if arm == "native" else arm] == visual.fingerprint
                )
                if arm == "native":
                    assert not read(dest / "answer.json")["torch_imported"]
                else:
                    result.update(internal=read(dest / "selection.json").get("seconds"))
                arm_results[arm] = result
            primer[lang] = dict(index=idx, commands=arm_results)
        engine = Shaper()
        for tag, (question, article) in EXAMPLES.items():
            prefix = folder / tag
            prefix.mkdir()
            p = engine(article)
            q = engine(question)
            # Encode the actual UTF-8 bytes one at a time. Some split characters.
            parts = [bytes([v]) for v in article.encode()]
            message = Pieces.external(parts)
            boundaries = message.coordinates(p.offsets)
            assert message.text == article and len(boundaries) == len(p.cells)
            path = prefix / "pieces.json"
            write(path, [b64encode(v).decode() for v in parts])
            commands = {
                "pages": [
                    "radial.quote_visual_page",
                    "--release",
                    run.PRIMARY,
                    "--question",
                    question,
                    "--source",
                    article,
                ],
                "shift": [
                    "radial.quote_glance",
                    "--arm",
                    "shift",
                    "--fit",
                    pins["shift"],
                    "--question",
                    question,
                    "--source-bytes",
                    path,
                    "--packet",
                ],
                "native": [
                    "radial.quote_glance_cpu",
                    "--fit",
                    pins["shift"],
                    *flags,
                    "--question",
                    question,
                    "--source-bytes",
                    path,
                ],
            }
            seen = {}
            target = root / tag
            target.mkdir()
            write(target / "input.json", dict(question=question, page=article, bytes=read(path)))
            (target / "source.png").write_bytes(p.cells.framed(min(len(p.cells), 48)))
            (target / "question.png").write_bytes(q.cells.framed(min(len(q.cells), 48)))
            for name, args in commands.items():
                r, answer, slot = cli(args, prefix / name)
                doc = read(prefix / name / ("answer.json" if name == "native" else "selection.json"))
                assert slot.subset(p.cells) == answer
                assert doc["question"] == q.fingerprint and doc["source"] == p.fingerprint
                display = p.recover(slot.left, answer)
                if name == "native":
                    assert doc["projection"]["text"] == display and not doc["torch_imported"]
                if name == "shift":
                    assert doc["reading"]["text"] == display
                    packet = (prefix / name / "answer.eqg").read_bytes()
                    from radial.glyph_input import GlyphInput

                    assert GlyphInput().unpack(packet) == answer
                    (target / "shift.eqg").write_bytes(packet)
                (target / (name + ".png")).write_bytes(answer.framed(min(len(answer), 24)))
                for suffix in ("edge", "html"):
                    (target / (name + "." + suffix)).write_bytes(
                        (prefix / name / ("answer." + suffix)).read_bytes()
                    )
                seen[name] = r | dict(reading=display)
            examples[tag] = dict(answers=seen, files={v.name: sha(v) for v in sorted(target.iterdir())})
    return dict(compiler=compiled, cold=primer, typed=examples)


def footprint(pins, models):
    result = {}
    for key in CPU:
        k = "shift" if key == "native" else key
        file = whole.CARD / "fit-pages.json" if key == "pages" else light.FOLDER / f"find-{k}.json"
        assert sha(file) == (run.PAGES if key == "pages" else pins[k])
        weight = Path(read(file)["file"])
        paths = [file, weight]
        if key == "pages":
            paths.append(base.CAMERA)
        cells = sum(p.stat().st_size for p in paths)
        result[key] = dict(
            files={str(p): sha(p) for p in paths},
            parameters=40566178 if key == "pages" else models[k]["parameters"],
            bytes=cells,
        )
    return result


def bnd(score, tape, match):
    if sha(audit.REPLAY) != match or read(audit.REPLAY)["bindings"] != audit.bindings(score, tape):
        raise ValueError("Need authentic comparison and parity verdict")
    assert sha(audit.LOG) == read(audit.REPLAY)["ledger"]
    return dict(score=score, replies=tape, parity=match, files={k: sha(k) for k in BOUND})


@torch.inference_mode()
def main(hardware, score, tape, match):
    if hardware not in ("cpu", "cuda") or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Pin one CPU with or without GPU")
    start = perf_counter()
    dest = OUT / hardware
    if dest.exists():
        raise FileExistsError(dest)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if hardware == "cpu":
        cg = cpu()
    identity = bnd(score, tape, match)
    release = read(run.FREEZE)["bindings"]
    assert release == run.fits(release["terminals"])
    pins = release["terminals"]["fits"]
    rows = choose(score)
    run.previous.fit.data.lens.numerical()
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp, (
        run.train.job(0.62) if hardware == "cuda" else nullcontext()
    ) as owner:
        path = Path(temp)
        start_energy = run.train.energy(owner.gpus) if owner else None
        dev = owner.device if owner else torch.device("cpu")
        assert owner is None or owner.gpus == (0,)
        result = execute(rows, pins, dev, hardware, path)
        end_energy = run.train.energy(owner.gpus) if owner else None
        if hardware == "cpu":
            result.update(samples(rows, pins, path))
        result.update(
            bindings=identity,
            hardware=hardware,
            cpu=next(iter(os.sched_getaffinity(0))),
            pages=[info(row) for row in rows],
            energy=[start_energy, end_energy],
            storage=footprint(pins, release["models"]),
            platform=platform.platform(),
            torch=str(torch.__version__),
            cost=run.previous.fit.resource(start) if owner else receipt(cg, start),
        )
        assert bnd(score, tape, match) == identity and perf_counter() - start < 5400
        write(path / "result.json", result)
        print(sha(path / "result.json"), result["cost"], flush=True)
        path.rename(dest)


if __name__ == "__main__":
    main(*sys.argv[1:])
