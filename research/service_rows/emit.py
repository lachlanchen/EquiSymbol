"""One warm workspace. Two ordinary calls to the installed batch reader."""

from collections import Counter
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import mkdtemp
import json
import os
import shutil
import sys

from . import study as s, panel
from .study import c

CODE = [
    *panel.CODE,
    s.R / "emit.py",
    "research/field_batches/launch.py",
    "equisymbol/paired_stream.py",
    *[
        f"equisymbol/field_studio/{k}.py"
        for k in ("__main__", "workspace", "release", "batch")
    ],
    "tools/ready_studio/runtime.py",
    "equisymbol/glyph_studio/profile.py",
    "equisymbol/glyph_studio/__init__.py",
    "equisymbol/answer_runs/desk.py",
    "equisymbol/letter_parts/port.py",
    "tools/read_glyphs.py",
]
DATA = "execution.json"


def installed():
    from tools import field_edition as install

    live = c.read(s.INSTALLED, s.ACTIVE)
    assert live["verified"]
    options, menus = install.candidates(s.ACTIVE, False)
    prefix = Path.home() / ".local"
    exe = prefix / "bin" / install.CMD
    desktop = prefix / "share/applications" / install.DESKTOP
    assert (
        exe.readlink() == options[1]
        and c.sha(exe) == live["command"]
        and desktop.read_bytes() == menus[1]
    )
    return live["command"]


def collect(root, folder, jobs, output):
    counts = Counter()
    raw = []
    seen = set()
    from research.field_batches.launch import check_record

    def save(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            for j, (job, (lang, row)) in enumerate(zip(jobs, output, strict=True)):
                assert j == job["index"] and lang == job["lang"]
                info = dict(n=j, lang=lang, output=row, streams={}, text={})
                raw.append(info)
                if "error" in row:
                    assert not row["complete"]
                    counts["failed"] += 1
                    continue
                assert (
                    job["mode"] == row["mode"] and row["folder"] == f"{row['line']:04d}"
                )
                where = root / lang / row["folder"]
                trace = c.read(where / "trace.json")
                assert trace["path"] == row["path"] and row["status"] == trace["status"]
                info["trace"] = trace
                for role in ("input", "question", "answer", "citation"):
                    location = where / role
                    if not location.exists():
                        continue
                    key = check_record(location)
                    if key not in seen:
                        z.write(location / "reading.eqr", key + ".eqr")
                        seen.add(key)
                    counts[role] += 1
                    info["streams"][role] = key
                    info["text"][role] = c.read(location / "record.json")["text"]
                assert all(x in info["streams"] for x in ("input", "question"))
                if "stream" in row:
                    assert row["stream"] == row["folder"] + "/answer/reading.eqr"
                    assert (
                        info["streams"]["answer"] == row["sha256"]
                        and info["text"]["answer"] == row["text"]
                    )
                else:
                    assert not row["complete"]
            z.write(root / "live.jsonl", "live.jsonl")
            for lang in panel.ASK:
                z.write(folder / panel.manifest(lang), panel.manifest(lang))

    files = {
        s.STREAMS: c.install(s.W / s.STREAMS, save),
        s.RECORDS: c.rows(s.W / s.RECORDS, raw),
    }
    with ZipFile(c.check(s.W / s.STREAMS, files[s.STREAMS])) as z:
        assert len(z.namelist()) == 3 + len(seen) and z.testzip() is None
    return files, len(seen), counts


def main(pin):
    os.umask(0o077)
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 14 << 30
    assert not (s.A / "emit.json").exists()
    doc = s.A / "panel.json"
    manifest = c.read(doc, pin)
    assert manifest["verified"] and manifest["stage"] == "panel"
    c.verify(manifest["bindings"])
    for f, h in manifest["files"].items():
        c.check(s.W / f, h)
    b = c.pins(
        [
            *CODE,
            s.INSTALLED,
            s.R / "study.py",
            doc,
            "tools/field_edition.py",
            "tools/ilm-field-studio",
        ]
    )
    command = installed()
    jobs = list(c.consume(s.W / s.PANEL, manifest["files"][s.PANEL]))
    assert len(jobs) == manifest["jobs"]
    folder = s.W.resolve()
    root = Path(mkdtemp(prefix="venue-review-", dir="/tmp"))
    with (s.W / "temporary").open("x") as f:
        f.write(str(root))
    from equisymbol.field_studio import batch, release
    from equisymbol.field_studio.__main__ import opened
    from equisymbol.glyph_studio import profile

    started = perf_counter()
    rows = []
    codes = {}
    profile.enable()
    with (root / "live.jsonl").open("x") as log, opened() as engine:
        for lang in panel.ASK:

            def save(row):
                assert jobs[len(rows)]["lang"] == lang
                rows.append([lang, row])
                print(json.dumps([lang, row], ensure_ascii=False), file=log, flush=True)
                if len(rows) % 20 == 0:
                    print(len(rows), round(perf_counter() - started, 2), flush=True)

            with (folder / panel.manifest(lang)).open("rb") as fd:
                codes[lang] = batch.run(
                    fd, folder, root / lang, engine, release.ACTIVE, save
                )
            assert codes[lang] in (0, 2, 3)
        assert engine.ready.large
        import torch

        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated(0)
    elapsed = perf_counter() - started
    assert engine.ready.closed and engine.ready.app is None
    restores = sum(
        1 for _, r in rows if r.get("loaded") and r.get("loading_seconds", 0) > 0
    )
    usage = dict(
        codes=codes,
        restores=restores,
        seconds=elapsed,
        allocated=peak,
        lines=c.sha(root / "live.jsonl"),
    )
    files = {DATA: c.save(s.W / DATA, usage)}
    print("closed", len(rows), usage, flush=True)
    saved, distinct, counts = collect(root, folder, jobs, rows)
    assert installed() == command and peak <= 18 << 30 and restores == 1
    s.close(
        "emit",
        t,
        b,
        {**files, **saved},
        panel=pin,
        command=command,
        process=usage,
        count=len(rows),
        distinct=distinct,
        packets=counts,
        installed=s.ACTIVE,
    )
    shutil.rmtree(root)


if __name__ == "__main__":
    main(*sys.argv[1:])
