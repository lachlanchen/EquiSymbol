"""Bind two visual atlas deliveries per question, with all earlier answers closed."""

from __future__ import annotations
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter
import torch
from playwright.sync_api import sync_playwright

from research.stream_legend import sha, write
from research.glyph_law.inputs import bounds, receipt
from .compile import LOCAL, DIR, PUBLIC, ATLAS, RECEIPT, authenticate, save, require
from .roster import RESERVE, SOURCES, roster

FREEZE = PUBLIC / "freeze.json"
RAW = LOCAL / "responses.jsonl.gz"
WORKER = DIR / "run.js"
INK = (Path("radial/offline/atlas_bridge.js"), Path("radial/offline/pen_input.js"))
TAGS = ("unchanged", "converted")


def bindings():
    return {
        str(p): sha(p)
        for p in [DIR / "emit.py", DIR / "roster.py", *INK, WORKER, ATLAS, RECEIPT, RESERVE, SOURCES]
    }


def panel_digest(panel):
    return sha256(json.dumps(panel, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_earlier_freeze(pin):
    require(sha(FREEZE) == pin, "Unbound predictions")
    reg = json.loads(FREEZE.read_bytes())
    require(bindings() == reg["bindings"] and sha(RAW) == reg["outputs"], "Mismatched handoff")
    authenticate(reg["relation"])
    rows, panel = roster()
    require(reg["panel"] == panel_digest(panel), "Supplement")
    return reg, rows, panel


def load(page, source, files, table):
    page.set_default_timeout(120_000)
    page.goto(ATLAS.resolve().as_uri(), wait_until="domcontentloaded")
    page.locator("body[data-ready=true] #read[aria-busy=false]").wait_for(state="attached")
    spec = {k: "press-" + k for k in files}
    for name, path in [("asset-pack", ATLAS), *((name, source / key) for key, name in spec.items())]:
        page.evaluate(
            """id=>{const i=document.createElement("input");i.id=id;i.type="file";i.hidden=true;document.body.appendChild(i)}""",
            name,
        )
        page.locator("#" + name).set_input_files(str(path.resolve()), timeout=120_000)
    program = (
        "(request)=>{\n"
        + "\n".join(f.read_text() for f in INK)
        + "\nreturn ("
        + WORKER.read_text().strip().rstrip(";")
        + ")(request);\n}"
    )
    return page.evaluate_handle(program, [spec, table])


def collect(reader, rows):
    t = perf_counter()
    found = Counter()
    signals = Counter()
    with gzip.GzipFile(str(RAW), "xb", mtime=0) as f:
        for i in range(0, len(rows), 48):
            batch = rows[i : i + 48]
            outputs = reader.evaluate(
                """async (m,Q)=>{
    const replies=[];
    for(const q of Q) replies.push(await m.request(q));
    return replies;
    }""",
                [r["question"] for r in batch],
            )
            for row, item in zip(batch, outputs, strict=True):
                n = len(row["question"])
                require(item["unlabelled"] == n == len(item["routes"]), "Length discrepancy")
                for tag in TAGS:
                    a = item[tag]
                    require(
                        0 <= a["position"] < n
                        and a["stop"] is True
                        and len(a["pointer"]) == n
                        and len(a["logits"]) == 49,
                        "Decision missing",
                    )
                    signals[tag] += 1
                found.update(item["routes"])
                line = json.dumps(dict(id=row["id"], **item), allow_nan=False, separators=(",", ":"))
                f.write(line.encode("ascii") + b"\n")
            if i % 960 == 0:
                print("paired", i + len(batch), round(perf_counter() - t, 2), flush=True)
    return dict(examples=signals, letters=found, elapsed=perf_counter() - t)


def main(pin):
    t = perf_counter()
    torch.set_num_threads(1)
    limit = bounds(8, False)
    require(not FREEZE.exists() and not RAW.exists(), "Existing predictions")
    mapping, images = authenticate(pin)
    rows, panel = roster()
    bind = bindings()
    LOCAL.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as play:
        save(images, Path(tmp))
        traffic = Counter()
        errors = []
        b = play.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            v = b.version
            c = b.new_context(offline=True, accept_downloads=False)
            p = c.new_page()
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on("request", lambda e: traffic.update([e.url.partition(":")[0]]))
            begin = perf_counter()
            handle = load(p, Path(tmp), images, mapping["enumeration"]["table"])
            boot = perf_counter() - begin
            print("ready", round(boot, 2), flush=True)
            try:
                stats = collect(handle, rows)
            finally:
                handle.dispose()
            c.close()
        finally:
            b.close()
    require(not errors and set(traffic) <= {"file", "blob", "data"}, (errors, traffic))
    require(
        bindings() == bind and stats["examples"] == dict.fromkeys(TAGS, len(rows)), "Enrollment changed"
    )
    out = sha(RAW)
    expense = receipt(limit, t)
    require(expense["seconds"] < 3600 and expense["swap_bytes"] == 0, "Budget")
    record = dict(
        schema="atlas.paired.v1",
        bindings=bind,
        relation=pin,
        outputs=out,
        browser=v,
        traffic=traffic,
        offline=True,
        boot=boot,
        panel=panel_digest(panel),
        cost=expense,
        **stats,
    )
    write(FREEZE, record)
    print("terminal", sha(FREEZE), stats["examples"])


if __name__ == "__main__":
    main(*sys.argv[1:])
