"""Single-device, browser-to-download replay with private book evidence."""

from collections import Counter
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import sys

from playwright.sync_api import sync_playwright
import torch

from equisymbol.visual_dialogue import web, reference, runtime
from research.sight import examples
from research.visual_library import choose as books
from . import interact, device, common as c


@contextmanager
def open_tab(model, folder, library=None, *, automatic=None):
    with web.Studio(0, model, library=library, automatic=automatic) as server:
        events = []

        class Receipt(web.Handler):
            def send(self, data):
                events.append(
                    json.loads(json.dumps(data, ensure_ascii=False, allow_nan=False))
                )
                super().send(data)

        server.RequestHandlerClass = Receipt
        owner = Thread(target=server.serve_forever)
        owner.start()
        try:
            with sync_playwright() as engine:
                browser = engine.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    tab = interact.Browser(browser, server.server_port, folder, events)
                    yield tab
                    assert not tab.errors, tab.errors
                finally:
                    browser.close()
        finally:
            server.shutdown()
            owner.join()


def totals(rows):
    by = {(r["note"], r["version"], r["q"]): r for r in rows}
    assert len(rows) == len(by) == 16

    def get(field):
        return sum(r[field] for r in rows)

    pages = notes = both = 0
    for k in examples.NOTES:
        for i in range(2):
            a, b = by[k, i, 0], by[k, i, 1]
            assert a["page"] == b["page"] and a["question"] != b["question"]
            notes += a["ink"] != b["ink"]
            both += a["exact"] and b["exact"]
            a, b = by[k, 0, i], by[k, 1, i]
            assert a["page"] != b["page"] and a["question"] == b["question"]
            pages += a["ink"] != b["ink"]
    return dict(
        n=len(by),
        exact=get("exact"),
        compact=get("compact"),
        occurs=get("occurs"),
        closed=get("closed"),
        steps=get("steps"),
        marks=get("marks"),
        pairs_exact=both,
        changes_question=notes,
        changes_page=pages,
        stream_s=get("stream_s"),
        submit_s=get("wall_s"),
    )


def run(model, folder, library=None):
    with open_tab(model, folder, library) as tab:
        if library is None:
            rows = tab.notes()
            summary = totals(rows)
            print("notes", summary, flush=True)
            choices, reused = tab.forms(model.proc)
            assert (
                len(
                    {
                        r["question"]
                        for r in choices
                        if r["key"] in ("json", "eqg", "printed")
                    }
                )
                == 1
            )
            data = dict(
                rows=rows,
                summary=summary,
                controls=choices,
                reused=reused,
                same_upload=choices[0]["ink"] == rows[0]["ink"],
            )
        else:
            rows = tab.books()
            data = dict(
                books=rows,
                states=Counter(row["status"] for row in rows),
                marks=sum(row["marks"] for row in rows),
                reader=library.about,
            )
    return dict(**data, files=tab.files, screens=tab.screens, model=model.about)


def bindings(arm, plan, dialogue, bookfit, bookscore):
    if arm not in ("predict", "untouched", "books"):
        raise ValueError("Choose registered browser operation")
    results = c.closed("result.json", dialogue)
    expected = results["bindings"][str(c.E / "predict.json")]
    training = c.closed("predict.json", expected)
    files = {
        **c.pins(
            [
                c.M / k
                for k in (
                    "session.py",
                    "exchange.py",
                    "runtime.py",
                    "layout.py",
                    "workspace.py",
                    "web.py",
                    "reference.py",
                )
            ]
        ),
        **c.pins(
            [
                c.R / "interact.py",
                c.R / "desk.py",
                c.R / "responses.py",
                "research/sight/examples.py",
            ]
        ),
        **c.pins(
            [c.M / "studio" / name for name in ("index.html", "style.css", "app.js")]
        ),
        **c.pins(sorted(examples.EXAMPLES.glob("*.*"))),
        **c.pins(device.DEVICE_CODE),
        str(c.E / "desk.md"): plan,
        str(c.E / "result.json"): dialogue,
        str(c.E / "predict.json"): expected,
    }
    book = None
    if arm == "books":
        b = books.E / "fit.json"
        s = books.E / "result.json"
        result = c.read(s, bookscore)
        c.verify(result["bindings"])
        info = c.read(b, bookfit)
        assert result["bindings"][str(b)] == bookfit
        files.update({str(s): bookscore, str(b): bookfit})
        book = info["weights"]
    c.verify(files)
    return files, None if arm == "untouched" else training["weights"], book


def trial(arm, plan, dialogue, bookfit=None, bookscore=None):
    clock = c.start()
    receipt = c.E / "desk" / (arm + ".json")
    root = c.W / "desk"
    folder = root / arm
    if folder.exists() or receipt.exists():
        raise FileExistsError(folder)
    root.mkdir(parents=True, exist_ok=True)
    examples.reproduce()
    files, expected, b = bindings(arm, plan, dialogue, bookfit, bookscore)
    with TemporaryDirectory(dir=root) as tmp:
        dest = Path(tmp) / arm
        dest.mkdir()
        with runtime.machine("0") as gpu:
            t = device.tick()
            model = runtime.load(
                "predict" if arm == "books" else arm, device=gpu, expected=expected
            )
            tm = device.tick()
            if arm == "books":
                with reference.Reader.open(model, "adapted", expected=b) as lib:
                    data = run(model, dest, lib)
            else:
                data = run(model, dest)
            spent = device.tick() - tm
            peak = torch.cuda.max_memory_allocated()
            assert peak <= 19 * device.GIB
        assert files == bindings(arm, plan, dialogue, bookfit, bookscore)[0]
        assert data["files"] == {f.name: c.sha(f) for f in dest.iterdir()}
        dest.rename(folder)
    # Only the authored examples can be exported for the public walkthrough.
    for name, pin in data["screens"].items():
        assert arm != "books"
        file = c.check(folder / (name + ".png"), pin)
        c.install(
            receipt.parent / arm / file.name, lambda f: f.write(file.read_bytes())
        )
    record = dict(
        arm=arm,
        bindings=files,
        load_s=tm - t,
        interaction_s=spent,
        peak=peak,
        cost=c.cost(clock),
        **data,
    )
    print("browser", arm, c.save(receipt, record), record["cost"], flush=True)


if __name__ == "__main__":
    trial(*sys.argv[1:])
