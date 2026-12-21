"""Reproduce the first typed browser call with joint and two-part prefill."""

from time import perf_counter
from pathlib import Path
import sys
from threading import Thread
from playwright.sync_api import sync_playwright
import cv2
from . import verify as v
from .verify import c, reading, page_room, start, W, E, LIMIT, CASES


def inspect(reader, folder):
    with page_room.Room(0, reader) as srv:
        server = Thread(target=srv.serve_forever)
        server.start()
        try:
            with sync_playwright() as pw:
                app = pw.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    tab = app.new_page(
                        viewport={"width": 1120, "height": 900}, accept_downloads=True
                    )
                    screen = v.Screen(tab, srv, folder, reader, reader)
                    tab.locator("#limit").evaluate(
                        "(s,k)=>s.add(new Option(String(k),String(k),true,true))", LIMIT
                    )
                    screen.enter(CASES[0][0])
                    call = screen.turn("browser", CASES[0][1])
                    return call.result.reused
                finally:
                    app.close()
        finally:
            srv.shutdown()
            server.join()


def compute(reader, folder, split):
    p, q, _ = CASES[0]
    x = reader.ingest(q)
    src = reader.ingest(p, page=True)
    scene = reading.perception.look(reader.camera, x, src, sight=False)
    t = perf_counter()
    with reader.model.stream(src.visual(), reuse=split) as stream:
        turn, _ = scene.write(stream, limit=LIMIT)
        doc, assets = turn.export(reader.model)
    wall = perf_counter() - t
    v.ink.exchange.save(folder, doc, assets)
    return dict(reused=turn.result.reused, wall_s=wall)


def run(policy):
    c.check(E / "protocol.md", policy)
    tick = start("reader-access-first", budget=20)
    cv2.setNumThreads(1)
    folder = W / "first"
    folder.mkdir()
    paths = [
        Path("research/reader_access") / name for name in ("first.py", "verify.py")
    ] + [
        E / "protocol.md",
        "equisymbol/reading.py",
        "equisymbol/stream_room.py",
        "equisymbol/page_room.py",
        "equisymbol/visual_dialogue/flow.py",
        "equisymbol/visual_dialogue/session.py",
        "equisymbol/visual_dialogue/reading.py",
        "equisymbol/visual_dialogue/surface.py",
    ]
    sources = c.pins(paths)
    with reading.open_reader(model="public", device="0", replay=True) as reader:
        rows = {
            k: compute(reader, folder / k, k == "split") for k in ("joint", "split")
        }
        rows["browser"] = dict(reused=inspect(reader, folder))
        for k, r in rows.items():
            d = c.read(folder / k / "reply.json")
            r.update(
                {
                    z: d[z]
                    for z in (
                        "path",
                        "answer",
                        "text",
                        "inputs",
                        "prompt_positions",
                        "files",
                        "stop",
                    )
                }
            )
            print(k, r["reused"], r["text"], str(r["answer"])[:500], flush=True)
        for k, r in rows.items():
            r["changed"] = [
                j for j, d in rows["joint"]["answer"].items() if d != r["answer"][j]
            ]
            r["changed_files"] = [
                j for j, d in rows["joint"]["files"].items() if d != r["files"].get(j)
            ]
            print(k, r["changed"], r["changed_files"])
        c.verify(sources)
        result = dict(
            reads=rows, about=reader.model.about, cost=c.cost(tick), bindings=sources
        )
    print(c.save(E / "first.json", result))


if __name__ == "__main__":
    run(sys.argv[1])
