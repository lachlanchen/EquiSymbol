"""Read the original question twice and verify the title before opening any page."""

from dataclasses import asdict
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

from equisymbol.visual_dialogue import (
    library,
    subject,
    surface,
    prompt,
    columns,
    verify_name,
)
from research.visual_dialogue import responses, device, common as c
from research.visual_library import capture as original, ledger
from research.visual_focus import replies as parent, alphabet
from .choose import v
from . import choose as d

PREVIOUS = "c39b2ad3dcd618629e7c259545a728fa6849be54c4c2c385c3435c7b324d5249"
ARMS = parent.ARMS
store_focus = parent.store_focus
choice = parent.choice
DEST = d.W / "emissions"
EMISSIONS = d.E / "emissions.json"
SEAL = d.E / "freeze.json"
FILES = parent.FILES
PANELS = ("verification",)


def pins(pin):
    files, model, prev = parent.pins(d.POINT)
    d.verify(pin)
    files.update(d.pins())
    files[str(d.SOURCE)] = pin
    files[str(parent.SEAL)] = PREVIOUS
    files.update(
        c.pins(
            [
                d.R / "replies.py",
                d.R / "grade.py",
                d.R / "seal.py",
                c.M / "verify_name.py",
                parent.d.R / "check.py",
                parent.d.R / "grade.py",
            ]
        )
    )
    c.verify(files)
    return files, model, prev


def write(book, proc, trunk, delta, eye, r, panel, z, seen):
    before = device.tick()
    pics = list(map(ledger.picture, r["questions"]))
    asks = [prompt.Plane.prepare(proc, q, prompt.ASK) for q in pics]
    ready = device.tick()
    focus = [eye.read(x) for x in pics]
    point_read = device.tick()
    headings = library.titles(trunk, proc, asks, delta)
    generated = device.tick()
    proofs = [
        asdict(
            verify_name.choose(
                im, t.text, t.complete, p.match.title if p.match else None
            )
        )
        for im, t, p in zip(pics, headings, focus, strict=True)
    ]
    checked = device.tick()
    t0 = [library.read_page(book, title) for title in headings]
    chosen = [
        choice(pos.title, title, old)
        for pos, title, old in zip(focus, headings, t0, strict=True)
    ]
    t1 = [
        library.read_page(book, title) if known is None else known
        for title, known, _ in chosen
    ]
    lookup = device.tick()
    old = original.page_jobs(trunk, proc, delta, asks, [p for p, _ in t0], False)
    done = device.tick()
    new = original.page_jobs(
        trunk,
        proc,
        delta,
        asks,
        [
            page if change else None
            for (page, _), (_, _, change) in zip(t1, chosen, strict=True)
        ],
        False,
    )
    end = device.tick()
    turns = []
    for j, q in enumerate(r["questions"]):
        actual = chosen[j]
        result = {}
        for name, (table, status), answer in zip(
            ARMS, (t0[j], t1[j]), (old[j], new[j] if actual[2] else old[j]), strict=True
        ):
            assert (answer is None) == (table is None)
            result[name] = dict(
                status=status,
                input=ledger.summary(table) if table else None,
                answer=ledger.archive(z, seen, answer) if answer is not None else None,
            )
        turns.append(
            dict(
                question=q["question"],
                generated=dict(
                    limit=columns.MAX_TITLE, **responses.archive(z, seen, headings[j])
                ),
                focus=store_focus(z, seen, focus[j]),
                arms=result,
                visual=proofs[j],
                reused=not actual[2],
            )
        )
    final = device.tick()
    return dict(panel=panel, rank=r["rank"], turns=turns), dict(
        rank=r["rank"],
        panel=panel,
        input_s=ready - before,
        point_s=point_read - ready,
        heading_s=generated - point_read,
        verify_s=checked - generated,
        lookup_s=lookup - checked,
        original_s=done - lookup,
        extra_s=end - done,
        archive_control_s=final - end,
    )


def emit(pin):
    clock = c.start()
    files, model, prev = pins(pin)
    rows = {"verification": d.fresh(pin)}
    if DEST.exists() or EMISSIONS.exists():
        raise FileExistsError(DEST)
    seen = set()
    gpu = {}
    counts = Counter()
    ledger_rows = []
    times = []
    with TemporaryDirectory(dir=d.W) as home:
        temp = Path(home) / "archive"
        temp.mkdir()
        with v.library() as book, ZipFile(temp / FILES[1], "x") as z:
            proc = original.prepare.views.processor()
            surface.partner()
            with device.open_reader(gpu) as trunk:
                delta = original.activate(trunk, prev, "adapted")
                abc = c.read(alphabet.ALPHABET, model["alphabet"])
                eye = subject.Locator.restore(
                    model["weights"], abc["shapes"], trunk.device
                )
                start = device.tick()
                for panel, group in rows.items():
                    for i, r in enumerate(group, 1):
                        result, cost = write(
                            book, proc, trunk, delta, eye, r, panel, z, seen
                        )
                        ledger_rows.append(result)
                        times.append(cost)
                        counts[panel] += len(result["turns"])
                        if i == 1 or i % 16 == 0:
                            print(
                                "replies",
                                panel,
                                i,
                                len(seen),
                                round(device.tick() - start, 2),
                                flush=True,
                            )
        assert gpu["base"] == prev["gpu"]["base"]
        c.rows(temp / FILES[0], ledger_rows)
        c.rows(temp / FILES[2], times)
        data = c.pins([temp / k for k in FILES])
        archive = {k: data[str(temp / k)] for k in FILES}
        c.verify(files)
        temp.rename(DEST)
    result = dict(
        bindings=files,
        fit=d.POINT,
        source=pin,
        files=archive,
        counts=counts,
        members=len(seen),
        gpu=gpu,
        cost=c.cost(clock),
        seconds={k: sum(x[k] for x in times) for k in times[0] if k.endswith("_s")},
    )
    print(
        "sealed", c.save(EMISSIONS, result), counts, result["seconds"], result["cost"]
    )


def verified(pin):
    r = c.read(EMISSIONS, pin)
    files, model, _ = pins(r["source"])
    if r["bindings"] != files or set(r["files"]) != set(FILES):
        raise ValueError("Missing binding")
    for name, h in r["files"].items():
        c.check(DEST / name, h)
    return r, model


if __name__ == "__main__":
    emit(*sys.argv[1:])
