"""Compare repeated page intake with client-owned visual memory. No answer key."""

from __future__ import annotations
from itertools import islice
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import shutil
import subprocess

from equisymbol import glyphs as api
from equisymbol.day import workbook as w
from research.visual_memory import study as s, requests as run
from research.visual_memory.study import c
from .browser import TARGET, ROOT, EXAMPLE, PRACTICE, PINS, sha
from .packets import saved, stable, BIN

PLAN = "46fb19eb1724c0c6040206f9bb770a2c54c586077564316d9d1edcccfd0c01d6"
PUBLIC = TARGET / "sequence.json"
LAUNCH = Path.home() / ".local/bin/ilm-glyphs"
FILES = [
    TARGET / "sequence.md",
    s.path(run.STAGE),
    Path("research/visual_memory/requests.py"),
    Path("research/visual_desk/packets.py"),
    Path("research/visual_desk/browser.py"),
    Path(__file__),
    Path("tools/ilm-glyphs"),
    Path("tests/test_open_glyph_page.py"),
    *(
        Path("equisymbol") / (nm + ".py")
        for nm in (
            "day/visual",
            "day/workbook",
            "day/workbook_models",
            "glyphs",
            "mark_sheet",
            "open_glyph_page",
            "visual_memory",
            "day/read",
            "turn_reader",
            "direct_release",
            "page_packets",
        )
    ),
]


def sources(pin):
    receipt = s.read(run.STAGE, pin)
    keep = list(c.consume(s.W / run.LEDGER, receipt["files"][run.LEDGER]))
    assert run.summary(keep) == receipt["results"]
    by_domain = {}
    available = []
    for row, index, image, queries in islice(run.emit.cases("clean"), 24):
        items = [u for u in keep if u["index"] == index]
        if len(items) == 6 and all("target" in k for k in items):
            assert all(k["page_sha"] == sha(image) for k in items)
            by_domain.setdefault(row["domain"], index)
            available.append((index, image, queries[:6], items))
    chosen = list(by_domain.values())
    chosen.extend(i for i, *_ in available if i not in chosen)
    cases = [x for x in available if x[0] in chosen[:5]]
    code = EXAMPLE / "page.eqg"
    assert sha(code) == PRACTICE
    cases.append(
        (
            -1,
            code.read_bytes(),
            [(EXAMPLE / f"{i:03d}" / "question.eqg").read_bytes() for i in (1, 2)],
            None,
        )
    )
    return cases, by_domain, receipt


def exchange(client, src, qs, method):
    rows = []
    before = perf_counter()
    if method == "open":
        with client.open(src) as book:
            for q in qs:
                rows.append(book.ask(q))
    elif method == "fresh":
        previous = None
        for q in qs:
            previous = client.ask(src, q, previous=previous)
            rows.append(previous)
    else:
        raise ValueError(method)
    return rows, perf_counter() - before


def signature(record):
    a = stable(record)
    for key in ("memory", "mass"):
        a.pop(key, None)
    return a


def check_pair(opened, fresh, ref):
    a, b = opened.record, fresh.record
    assert signature(a) == signature(b)
    assert set(opened.strips) == set(fresh.strips)
    for k, u in opened.strips.items():
        other = fresh.strips[k]
        assert (u.eqg, u.png) == (other.eqg, other.png)
    if ref is not None:
        target = ref["target"]
        spot = (a["locations"] or [{}])[0]
        raw = a["strips"]
        assert (spot.get("start"), spot.get("stop"), a["memory"]["slot"]) == (
            target["start"],
            target["stop"],
            target["slot"],
        )
        assert a["used_previous"] == target["used"] and a["mass"] == target["prior"]
        assert (
            raw["answer"]["packet"],
            raw.get("original", raw["answer"])["packet"],
        ) == (target["answer"], target["origin"])
        assert a["bookmark"]["check"] == target["query"]
    diff = abs(a["mass"] - b["mass"])
    if b.get("memory", {}).get("route") != "certified":
        assert diff == 0
    return dict(
        mass_difference=diff,
        answer=sha(opened.emission.eqg),
        page=sha(opened.page.eqg),
        history=a["used_previous"],
        act=a["action"],
        files=len(a["strips"]),
    )


def launcher(name, expected, retain):
    assert LAUNCH.is_symlink() and LAUNCH.samefile(BIN)
    with TemporaryDirectory(prefix="visual-series-") as t:
        root = Path(t)
        assert not root.resolve().is_relative_to(Path.cwd().resolve())
        cmd = [
            str(LAUNCH),
            "read",
            "--reader",
            name,
            "--page-file",
            "page.eqg",
            "--out",
            "out",
        ]
        shutil.copyfile(EXAMPLE / "page.eqg", root / "page.eqg")
        for i in (1, 2):
            q = f"q{i}.eqg"
            shutil.copyfile(EXAMPLE / f"{i:03d}" / "question.eqg", root / q)
            cmd.extend(["--question-file", q])
        start = perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=250,
        )
        elapsed = perf_counter() - start
        assert proc.returncode == 0, proc.stderr[-650:]
        out = root / "out"
        index = json.loads((out / "index.json").read_bytes())
        assert (
            index["reader"] == name
            and not index["independent"]
            and len(index["rows"]) == len(expected) == 2
        )
        assert index["rows"] == [json.loads(line) for line in proc.stdout.splitlines()]
        for part, r in zip(index["rows"], expected, strict=True):
            file = out / part["record"]
            assert sha(file) == part["sha256"]
            record = saved(file.parent)
            assert stable(record) == json.loads(json.dumps(stable(r.record)))
            for k, stream in r.strips.items():
                fname = "decline" if k == "answer" and r.answer is None else k
                for nv, data in stream.files(fname).items():
                    assert (file.parent / nv).read_bytes() == data
        shutil.copytree(out, retain)
        return dict(
            seconds=elapsed,
            restore=index["restore_s"],
            index=sha(out / "index.json"),
            calls=2,
            answers=[sha(r.emission.eqg) for r in expected],
        )


def controls(reader, cases):
    _, page, questions, _ = cases[-1]
    assert cases[0][0] >= 0
    with reader.open(page) as source, reader.open(cases[0][1]) as other:
        a = source.ask(questions[0])
        d = other.ask(cases[0][2][0])
        assert d.page.eqg != a.page.eqg
        source.ask(questions[1])
        source.reset()
        assert stable(source.ask(questions[0]).record) == stable(a.record)
        other.reset()
        assert stable(other.ask(cases[0][2][0]).record) == stable(d.record)
    try:
        source.ask(questions[0])
    except ValueError as e:
        assert "closed" in str(e)
    else:
        raise AssertionError("Accepted query after close")
    return dict(resets=2, interleaved=True, closed=True)


def timed_runs(name, cases, retain):
    reader = api.Reader(name)
    start = perf_counter()
    reader._desk.load(name)
    restore = perf_counter() - start
    details = controls(reader, cases)
    ledger = []
    first = {}
    for turn in range(2):
        for idx in range(len(cases)) if turn == 0 else reversed(range(len(cases))):
            i, page, questions, ref = cases[idx]
            if name != "english":
                ref = None
            results = {}
            clock = {}
            for method in ["open", "fresh"] if (idx + turn) % 2 else ["fresh", "open"]:
                results[method], clock[method] = exchange(
                    reader, page, questions, method
                )
            checks = []
            for j, (opened, fresh) in enumerate(
                zip(results["open"], results["fresh"], strict=True)
            ):
                item = check_pair(opened, fresh, ref[j] if ref else None)
                if turn:
                    assert item == first[i][j]
                if i == -1 and name == "cited":
                    assert item["answer"] == PINS[j]
                checks.append(item)
            if not turn:
                first[i] = checks
            ledger.append(
                dict(
                    reader=name,
                    index=i,
                    pass_index=turn,
                    first=next(iter(results)),
                    durations=clock,
                    turns=checks,
                )
            )
            if i == -1:
                practice = results["open"]
            print(
                name,
                turn,
                i,
                len(questions),
                *(round(clock[k], 3) for k in ["open", "fresh"]),
                flush=True,
            )
    for i, *_ in cases:
        assert {r["first"] for r in ledger if r["index"] == i} == {"open", "fresh"}

    def totals(cond):
        return {
            key: sum(r["durations"][key] for r in ledger if cond(r))
            for key in ("fresh", "open")
        }

    passes = [totals(lambda r: r["pass_index"] == t) for t in range(2)]
    photos = totals(lambda r: r["index"] != -1)
    report = dict(
        model=w.READERS[name]["pin"],
        restore_s=restore,
        passes=passes,
        photos=photos,
        faster=all(t["open"] < t["fresh"] for t in passes + [photos]),
        controls=details,
        pairs=sum(len(r["turns"]) for r in ledger),
        maximum_delta=max(v["mass_difference"] for r in ledger for v in r["turns"]),
        launcher=launcher(name, practice, retain / name),
    )
    return ledger, report


def main(pin, tag):
    import torch

    os.umask(0o077)
    torch.set_num_threads(1)
    assert valid_tag(tag)
    tick = c.start()
    assert int(c.cost(tick)["memory.max"]) <= 8 << 30
    assert sha(TARGET / "sequence.md") == PLAN and not PUBLIC.exists()
    assert not torch.cuda.is_available()
    b = c.pins(FILES)
    cases, domains, status = sources(pin)
    if status["verified"]:
        assert w.workbook_models.FOCUS["verification"] == pin
    assert status["reuse"] == w.workbook_models.REUSE
    folder = ROOT / tag
    folder.mkdir(mode=0o700, exist_ok=False)
    reports = {}
    ledger = []
    for name in ["cited", "english"] if status["verified"] else ["cited"]:
        rows, reports[name] = timed_runs(name, cases, folder)
        ledger.extend(rows)
    log = folder / "checks.jsonl.gz"
    digest = c.rows(log, ledger)
    assert list(c.consume(log, digest)) == ledger
    assert sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) < 1 << 30
    c.verify(b)
    cost = c.cost(tick)
    assert cost["memory.swap.peak"] == "0"
    summary = dict(
        verified=True,
        application=pin,
        protocol=PLAN,
        bindings=b,
        cost=cost,
        selected=[i for i, *_ in cases if i != -1],
        domains=domains,
        missing_domains=5 - len(domains),
        private=digest,
        readers=reports,
    )
    identity = c.save(PUBLIC, summary)
    print("result", identity, flush=True)


def valid_tag(tag):
    return tag.isalnum() and len(tag) <= 32


if __name__ == "__main__":
    main(*sys.argv[1:])
