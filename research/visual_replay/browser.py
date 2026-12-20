"""Compare all physical files and scores visible through both virtual book and bare reader."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import cv2
from playwright.sync_api import sync_playwright
import torch

from equisymbol import book_chat as site
from equisymbol.visual_dialogue import consult, flow, runtime, surface
from research.consultation import visit
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_input import room
from research.visual_dialogue import common as c, device
from . import trial as t


def all_files(folder):
    return {
        str(p.relative_to(folder)): c.sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def standard(reader, folder):
    """Replay the ordinary requests on the same book-enabled interface."""
    with site.Room(0, reader) as server:
        owner = Thread(target=server.serve_forever)
        owner.start()
        try:
            with sync_playwright() as pw:
                b = pw.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    tab = b.new_page(
                        viewport={"width": 1080, "height": 840}, accept_downloads=True
                    )
                    return visit.Browser(tab, server, folder).run()
                finally:
                    b.close()
        finally:
            server.shutdown()
            owner.join()


def compare(original, fresh):
    def cases(root):
        output = {}
        for p in sorted(root.glob("*/reply.json")):
            item = c.read(p)
            # The runtime metadata records the new method. Everything else,
            # including the EQG packets, geometry and the actual IDs, must match.
            item.pop("model")
            for k, pin in item["files"].items():
                c.check(p.parent / k, pin)
            output[p.parent.name] = item
        return output

    a, b = cases(original), cases(fresh)
    displays = ["answer.eqg", "answer.png", "decisions.eqg", "decisions.png"]
    stats = {
        k: sum(
            k in v["files"] and v["files"][k] == b.get(n, {}).get("files", {}).get(k)
            for n, v in a.items()
        )
        for k in displays
    }
    return dict(
        original=len(a),
        fresh=len(b),
        equal=sum(v == b.get(n) for n, v in a.items()),
        decisions=sum(len(v["answer"]["feedback"]) for v in a.values()),
        streams=stats,
        match=bool(a and a == b),
    )


def run(panel, plain, book):
    start = c.start()
    cv2.setNumThreads(1)
    final = t.W / "browser"
    receipt = t.E / "browser.json"
    if final.exists() or receipt.exists():
        raise FileExistsError(final)
    test = c.read(t.E / "result.json", panel)
    if not test["eligible"]:
        raise ValueError("Unqualified accelerated reading")
    old = c.read(room.E / "room/predict.json", plain)
    before = room.W / "room/predict"
    books = c.read(visit.RESULT, book)
    if old["files"] != all_files(before) or books["files"] != all_files(visit.DEST):
        raise ValueError("Prior browser session changed")
    refs = {
        **test["bindings"],
        **old["bindings"],
        **books["bindings"],
        str(t.E / "result.json"): panel,
        str(visit.RESULT): book,
        str(room.E / "room/predict.json"): plain,
        **c.pins([t.R / "browser.py", Path("research/visual_input/room.py")]),
    }
    c.verify(refs)
    with TemporaryDirectory(dir=t.W) as tmp:
        root = Path(tmp) / "out"
        for sub in ["regular", "books"]:
            (root / sub).mkdir(parents=True)
        with job(0.78) as own:
            initial = energy(own.gpus)
            begin = device.tick()
            base = runtime.load(
                "predict", device=own.device, expected=old["model"]["adapter"]
            )
            assert base.about == old["model"]
            surface.partner()
            setup = device.tick()
            model = flow.Reader(base)
            with consult.Books(model, expanded=True) as reader:
                assert reader.about["index"] == books["model"]["index"]
                ready = device.tick()
                regular = standard(reader, root / "regular")
                changed = device.tick()
                checked = visit.visit(reader, root / "books")
                completed = device.tick()
                about = reader.about
            final_energy = energy(own.gpus)
            stats = dict(
                total_s=completed - begin,
                start_s=ready - begin,
                program_and_books_s=ready - setup,
                reading_s=changed - ready,
                book_s=completed - changed,
                initial=initial,
                final=final_energy,
                whole_board_j=device.difference(initial, final_energy),
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
            assert stats["peak_bytes"] <= 19 << 30
        board = compare(before, root / "regular")
        notes = compare(visit.DEST, root / "books")
        statuses = (
            all(
                {k: v for k, v in info.items() if k not in ("elapsed", "lookup_s")}
                == {
                    k: v
                    for k, v in books["cases"][name].items()
                    if k not in ("elapsed", "lookup_s")
                }
                for name, info in checked["cases"].items()
            )
            and checked["cases"].keys() == books["cases"].keys()
        )
        assert checked["other"] == books["other"]
        transferred = all(regular[f] for f in ("stream_equal", "page_equal", "swapped"))
        eligible = board["match"] and notes["match"] and transferred and statuses
        files = all_files(root)
        c.verify(refs)
        root.rename(final)
    record = dict(
        bindings=refs,
        model=about,
        gpu=stats,
        regular=board,
        books=notes,
        status_parity=statuses,
        edit=transferred,
        files=files,
        eligible=eligible,
        cost=c.cost(start),
    )
    print("replayed", c.save(receipt, record), board, notes, eligible, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
