"""Confirm the same public reader on multiple turns, different sources and the reference book."""

import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import torch

from equisymbol import reading as api
from equisymbol.visual_dialogue import consult, runtime, flow
from research.mixed_reading import interface as visit
from research.visual_replay.browser import all_files

from .check import E, W, R, c, prior, device, fast, surface
from .panel import passed

SCREEN = E / "browser.json"
DEST = W / "application"
FIELDS = ("state", "complete", "proposed", "entry", "drawings")


def read(root):
    items = {}
    for file in root.glob("*/reply.json"):
        doc = c.read(file)
        for name, key in doc["files"].items():
            c.check(file.parent / name, key)
        doc.pop("model")
        for opt in doc.get("optics", {}).values():
            opt.pop("seconds")
        items[file.parent.name] = doc
    return items


def compare(root):
    result = {}
    ok = True
    for kind in ("plain", "books", "mixed"):
        left, right = [read(root / name / kind) for name in ("segmented", "continuous")]
        if not left or set(left) != set(right):
            raise ValueError("Application paths did not visit the same examples")
        equal = sum(left[k] == right[k] for k in left)
        result[kind] = dict(
            total=len(left),
            equal=equal,
            decisions=sum(len(a["answer"]["feedback"]) for a in left.values()),
            streams={
                f: sum(a["files"][f] == right[n]["files"][f] for n, a in left.items())
                for f in ("answer.eqg", "answer.png", "decisions.eqg", "decisions.png")
            },
        )
        ok &= left == right
    x, y = [
        c.read(root / name / "books/records.json")
        for name in ("segmented", "continuous")
    ]
    same = (
        x.keys() == y.keys()
        and bool(x)
        and all(x[n][k] == y[n][k] for k in FIELDS for n in x)
    )
    return dict(
        turns=result, book_cases=len(x), book_equivalent=same, matched=bool(ok and same)
    )


def visit_one(owner, factory, folder):
    folder.mkdir()
    begin = device.tick()
    model = factory(owner)
    built = device.tick()
    with consult.Books(model, expanded=True) as books:
        reader = api.Reader(model, books)
        ready = device.tick()
        plain = visit.exercise(reader, folder / "plain", "run")
        book = visit.exercise(reader, folder / "books", "study")
        notes = visit.exercise(reader, folder / "mixed", "notes", reader)
        stop = device.tick()
        checks = dict(
            stream=plain["stream_equal"],
            restored=plain["page_equal"],
            changed=plain["swapped"],
            inline=all(
                y["same_api"] and y.get("same_packet", True) for y in notes.values()
            ),
        )
        return dict(
            program_s=built - begin,
            book_s=ready - built,
            run_s=stop - ready,
            statuses=checks,
            book_cases=len(book["cases"]),
            model=model.about,
        )


def run(pin):
    tick = c.start()
    cv2.setNumThreads(1)
    if SCREEN.exists() or DEST.exists():
        raise FileExistsError(SCREEN)
    panel = c.read(E / "result.json", pin)
    c.verify(panel["bindings"])
    for name, value in panel["files"].items():
        c.check(W / "comparison" / name, value)
    if not passed(panel["arms"]) or not panel["passed"]:
        raise ValueError("This build cannot be offered as a faster option")
    files = [
        R / "browser.py",
        Path("research/mixed_reading/interface.py"),
        "research/visual_replay/browser.py",
        "research/consultation/visit.py",
        "equisymbol/reading.py",
        "equisymbol/book_chat.py",
        "equisymbol/stream_room.py",
        c.M / "consult.py",
        c.M / "mixed.py",
        c.M / "perception.py",
        *visit.plain.CODE,
    ]
    for name in ("interleaved_ui", "book_chat_ui"):
        files.extend(
            x
            for x in sorted((Path("equisymbol") / name).iterdir())
            if x.suffix in (".css", ".js")
        )
    refs = {str(E / "result.json"): pin, **panel["bindings"], **c.pins(files)}
    c.verify(refs)
    arms = {}
    with TemporaryDirectory(dir=W) as tmp:
        root = Path(tmp) / "interface"
        root.mkdir()
        with device.job(0.78) as own:
            assert own.gpus == (0,)
            initial = device.energy(own.gpus)
            model_record = c.closed(
                "predict.json",
                c.closed("single.json", prior.SINGLE)["bindings"][
                    str(c.E / "predict.json")
                ],
            )
            model = runtime.load(
                "predict", device=own.device, expected=model_record["weights"]
            )
            surface.partner()
            for name, factory in (
                ("segmented", flow.Reader),
                ("continuous", fast.Reader),
            ):
                arms[name] = visit_one(model, factory, root / name)
                gc.collect()
                torch.cuda.synchronize()
            final = device.energy(own.gpus)
            gpu = dict(
                before=initial,
                after=final,
                joules=device.difference(initial, final),
                peak=torch.cuda.max_memory_allocated(),
            )
            if gpu["peak"] > 19 << 30:
                raise MemoryError("Outside device budget")
        check = compare(root)
        ok = check["matched"] and all(
            all(a["statuses"].values()) for a in arms.values()
        )
        c.verify(refs)
        files = all_files(root)
        root.rename(DEST)
    result = dict(
        bindings=refs,
        files=files,
        arms=arms,
        check=check,
        gpu=gpu,
        passed=ok,
        cost=c.cost(tick),
    )
    print("browser", ok, c.save(SCREEN, result), check, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
