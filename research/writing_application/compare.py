"""Perform an external command and all 60 research requests, without grading."""

from pathlib import Path
import json
import os
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
from playwright.sync_api import sync_playwright
import torch
from radial.ilm.tokens import vocabulary
from . import study as s
from .study import c, a, examples, A, W


def draw():
    with sync_playwright() as pw:
        app = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            tab = app.new_page(
                viewport={"width": 1024, "height": 1400},
                device_scale_factor=1,
                locale="en-US",
            )
            photos = []
            for _, body, q, _ in s.roster():
                photos.append(
                    (examples.screen(tab, body, True), examples.screen(tab, q, False))
                )
            return photos, app.version
        finally:
            app.close()


def fresh(case):
    for f, b in zip(("p.png", "q.png"), case, strict=True):
        (W / f).write_bytes(b)
    command = [
        Path("tools/ilm-trace").resolve(),
        "--page",
        "p.png",
        "--read",
        "q.png",
        "--out",
        "answer",
    ]
    begin = perf_counter()
    result = subprocess.run(command, cwd=W, capture_output=True, timeout=240)
    info = dict(seconds=perf_counter() - begin, code=result.returncode)
    if result.returncode:
        sys.stderr.write(result.stderr.decode(errors="replace")[-1800:])
        return None, info
    target = W / "answer"
    info["stdout"] = json.loads(result.stdout)
    info["viewer"] = c.sha(target / "index.html")
    return a.Trial(
        c.read(target / "trace.json"),
        {
            p.name: p.read_bytes()
            for p in target.iterdir()
            if p.name not in ("trace.json", "index.html")
        },
    ), info


def requesting(view, text, photos, runs):
    if view == "typed":
        return text
    if view == "ids":
        return tuple(list(vocabulary().encode(v)) for v in text)
    if view == "picture":
        return photos
    basis, suffix = ("typed", "") if view == "glyphs" else ("picture", "-proposed")
    return tuple(
        runs[basis].files[field + suffix + ".eqg"] for field in ("page", "question")
    )


def main(past):
    t = c.start()
    os.umask(0o077)
    assert int(c.cost(t)["memory.max"]) <= 14 << 30
    c.check(s.STUDY / "check.json", past)
    c.check(A / "protocol.md", s.PLAN)
    roster = list(s.roster())
    assert len(roster) == 12
    fixed = c.pins(
        [
            A / "protocol.md",
            s.STUDY / "check.json",
            s.ITEMS,
            "research/passage_application/examples.py",
            "tools/ilm-trace",
            *s.CODE,
            "equisymbol/trace_view.html",
            "equisymbol/trace_view.py",
            "equisymbol/trace_view.js",
            s.R / "browser.py",
            s.R / "study.py",
            s.R / "compare.py",
            s.R / "verify.py",
            *[A.parent / r[0] / "README.md" for r in roster],
        ]
    )
    W.mkdir(parents=True)
    photos, version = draw()
    cli, isolated = fresh(photos[0])
    torch.set_num_threads(1)
    begin = perf_counter()
    model = a.WriterStudy.load()
    torch.cuda.synchronize()
    restore = perf_counter() - begin
    records = []
    memory = {}

    def add(blob):
        key = c.digest(blob)
        if memory.setdefault(key, blob) != blob:
            raise ValueError("Bad digest")
        return key

    for i, ((key, p, q, _), pictured) in enumerate(zip(roster, photos, strict=True)):
        runs = {}
        for view in s.METHODS:
            row = dict(
                example=i,
                source=key,
                view=view,
                record=None,
                error=None,
                originals=list(map(add, pictured)),
                payloads={},
            )
            begin = perf_counter()
            try:
                u, v = requesting(view, (p, q), pictured, runs)
                out = runs[view] = model.ask(u, v)
                torch.cuda.synchronize()
            except (ValueError, KeyError, ArithmeticError) as e:
                print("input", i, view, repr(e), flush=True)
                row["error"] = type(e).__name__
            else:
                row["record"] = out.record
                row["payloads"] = {n: add(d) for n, d in out.files.items()}
            row["seconds"] = perf_counter() - begin
            records.append(row)
        if i == 0:
            test = runs.get("picture")
            isolated["same"] = bool(cli and test and cli == test)
            if cli:
                isolated["files"] = {n: add(b) for n, b in cli.files.items()}
                isolated["record"] = cli.record
        print(
            "requests",
            len(records),
            sum(r["error"] is not None for r in records),
            flush=True,
        )
    assert torch.cuda.max_memory_allocated() < 23 << 30 and len(records) == 60

    def pack(fd):
        with ZipFile(fd, "w", compression=ZIP_DEFLATED, compresslevel=3) as store:
            for name, blob in sorted(memory.items()):
                store.writestr(name, blob)

    hashes = {
        "replies.zip": c.install(A / "replies.zip", pack),
        "calls.jsonl.gz": c.rows(A / "calls.jsonl.gz", records),
    }
    c.verify(fixed)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] < 25 * 60
    assert (
        sum(f.stat().st_size for d in (A, W) for f in d.rglob("*") if f.is_file())
        < 480 << 20
    )
    print(
        "run",
        c.save(
            A / "run.json",
            dict(
                bindings=fixed,
                files=hashes,
                study=past,
                external=isolated,
                chromium=version,
                restore_s=restore,
                device=torch.cuda.get_device_name(0),
                allocated=torch.cuda.max_memory_allocated(),
                cost=cost,
                unique=len(memory),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
