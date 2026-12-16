"""Check a complete atlas handoff off line, with no earlier responses open."""

from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from playwright.sync_api import sync_playwright
import torch

from research.stream_legend import sha, write
from research.glyph_law.inputs import bounds, receipt
from ..compile import ATLAS, require, save
from ..roster import RESERVE, SOURCES, roster
from ..emit import panel_digest
from .inventory import PUBLIC, DIR, LOCAL, MAP, BRIDGE, load

FREEZE = PUBLIC / "freeze.json"
RAW = LOCAL / "replay.jsonl.gz"
WORKER = DIR / "replay.js"
INK = (BRIDGE, Path("radial/offline/pen_input.js"))


def bindings():
    files = [
        DIR / "replay.py",
        DIR.parent / "emit.py",
        DIR.parent / "roster.py",
        *INK,
        WORKER,
        ATLAS,
        MAP,
        RESERVE,
        SOURCES,
    ]
    return {str(p): sha(p) for p in files}


def open_atlas(page, source, files, table):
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


def collect(endpoint, rows):
    counts = Counter()
    begin = perf_counter()
    n = 0
    with gzip.GzipFile(str(RAW), "xb", mtime=0) as f:
        for i in range(0, len(rows), 64):
            batch = rows[i : i + 64]
            answer = endpoint.evaluate(
                """async (m, texts)=>{
    const out=[];
    for(const s of texts)out.push(await m.request(s));
    return out;
   }""",
                [v["question"] for v in batch],
            )
            for x, item in zip(batch, answer, strict=True):
                r = item["answer"]
                size = len(x["question"])
                require(
                    item["unlabelled"] == len(item["routes"]) == size
                    and len(r["pointer"]) == size
                    and r["stop"]
                    and 0 <= r["position"] < size,
                    "Invalid response",
                )
                counts.update(item["routes"])
                f.write(
                    (
                        json.dumps(dict(id=x["id"], **item), separators=(",", ":"), allow_nan=False)
                        + "\n"
                    ).encode("ascii")
                )
                n += 1
            if i % 1024 == 0:
                print("seen", n, round(perf_counter() - begin, 3), flush=True)
    return n, counts


def main(pin):
    t = perf_counter()
    torch.set_num_threads(1)
    limit = bounds(8, False)
    require(not RAW.exists() and not FREEZE.exists(), "Previous responses")
    bind = bindings()
    entry, data = load(pin)
    cases, panel = roster()
    LOCAL.mkdir(parents=True, exist_ok=True)
    issues = []
    traffic = Counter()
    with TemporaryDirectory() as tmp, sync_playwright() as handle:
        save(data, Path(tmp))
        b = handle.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            version = b.version
            c = b.new_context(offline=True, accept_downloads=False)
            p = c.new_page()
            p.on("pageerror", lambda e: issues.append(str(e)))
            p.on("request", lambda r: traffic.update([r.url.partition(":")[0]]))
            prepared = open_atlas(p, Path(tmp), data, entry["audit"]["table"])
            ready = perf_counter() - t
            try:
                n, stats = collect(prepared, cases)
            finally:
                prepared.dispose()
            c.close()
        finally:
            b.close()
    require(set(traffic) <= {"file", "blob", "data"} and not issues, (traffic, issues))
    require(bind == bindings() and n == 6882, "Invalid release")
    expense = receipt(limit, t)
    require(expense["seconds"] < 3600 and not expense["swap_bytes"], "Budget")
    write(
        FREEZE,
        dict(
            schema="atlas.complete.delivery.v1",
            bindings=bind,
            inventory=pin,
            outputs=sha(RAW),
            examples=n,
            browser=version,
            traffic=traffic,
            offline=True,
            ready=ready,
            cost=expense,
            panel=panel_digest(panel),
            letters=stats,
        ),
    )
    print("terminal", sha(FREEZE), n)


if __name__ == "__main__":
    main(*sys.argv[1:])
