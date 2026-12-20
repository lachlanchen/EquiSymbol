"""Authenticate the two readers and collect only their physical outputs."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import sys
from radial.stream_folio import png
from equisymbol.visual_dialogue import library, subject, ink, surface, prompt, columns
from research.visual_dialogue import responses, device, common as c
from research.visual_library import capture as original, ledger, phrasing
from .choose import vl, v
from . import choose as d, fit, alphabet, questions

ARMS = ("generated", "point")
PANELS = ("fresh", "reused")
DEST = d.W / "emissions"
EMISSIONS = d.E / "emissions.json"
SEAL = d.E / "freeze.json"
FILES = ("claims.jsonl.gz", "packets.zip", "costs.jsonl.gz")


def pins(pin):
    model = fit.verify(pin)
    prev = original.fit.check(d.MODEL)
    files = {
        **model["bindings"],
        **prev["bindings"],
        str(fit.FIT): pin,
        **c.pins(
            [
                d.R / "replies.py",
                d.R / "grade.py",
                d.R / "check.py",
                vl.R / "grade.py",
                c.M / "subject.py",
                *ledger.CODE,
            ]
        ),
    }
    c.verify(files)
    return files, model, prev


def lists(model):
    return dict(fresh=d.fresh(model["source"]), reused=vl.source(d.SHELF, "review"))


def slot(r, q):
    # Location for scoring only. The review phrases put the subject before
    # the field requests. Recompute the paired printer address if the same
    # character also occurs as part of the surrounding sentence.
    key = phrasing.title_key(r)
    zh = q["zh"]
    token = phrasing.marked("@", phrasing.choose(key + "/quotes/" + str(zh)), zh)
    bank = phrasing.EVALUATE[0][zh]
    fmt = bank[phrasing.choose(key + "/question/" + str(zh)) % len(bank)]
    prefix = fmt.format(w=token, a="", b="").split("@")[0]
    if not q["text"].startswith(prefix + r["title"]):
        raise ValueError("Label address")
    return len(prefix)


def localized(book, r, q, j):
    table = ledger.presented(book, r)["clear"]
    shapes = [g.ink for g in table.rows if g.field in v.STAGES]
    ix = (int(r["rank"][:8], 16) + j) % len(shapes)
    pattern = shapes[ix]
    k = slot(r, q)
    args = (q["text"], q["serif"], q["damage"], k)
    view, real = questions.imprint(*args)
    assert ink.visual_hash(view) == q["question"]
    altered, target = questions.imprint(*args, pattern)
    assert real == target and altered.size == view.size
    return target, altered, pattern.digest


def store_focus(z, seen, point):
    record = point.record()
    if point.crop is not None:
        data = png(point.crop.original())
        sha = c.digest(data)
        if sha not in seen:
            member = ZipInfo(sha + ".png")
            member.compress_type = ZIP_DEFLATED
            z.writestr(member, data)
            seen.add(sha)
        record["file"] = sha
    return record


def choice(p, t, t0):
    # An accepted address is binding. In particular, do not back off after
    # seeing the proposed page, its renderability or any generated reply.
    if p is None:
        return t, t0, False
    return p, None, not (t.complete and t.text == p.text)


def write(book, proc, trunk, delta, eye, r, panel, z, seen):
    before = device.tick()
    pics = list(map(ledger.picture, r["questions"]))
    asks = [prompt.Plane.prepare(proc, q, prompt.ASK) for q in pics]
    ready = device.tick()
    focus = [eye.read(x) for x in pics]
    point_read = device.tick()
    headings = library.titles(trunk, proc, asks, delta)
    generated = device.tick()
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
                reused=not actual[2],
            )
        )
    # Only the separate, no-identification intervention needs the source drawing.
    if panel == "fresh" and r["pool"] == "sign":
        for j, q in enumerate(r["questions"]):
            _, image, digest = localized(book, r, q, j)
            turns[j]["altered"] = dict(
                source=ink.visual_hash(image),
                drawing=digest,
                focus=store_focus(z, seen, eye.read(image, identify=False)),
            )
    final = device.tick()
    return dict(panel=panel, rank=r["rank"], turns=turns), dict(
        rank=r["rank"],
        panel=panel,
        input_s=ready - before,
        point_s=point_read - ready,
        heading_s=generated - point_read,
        lookup_s=lookup - generated,
        original_s=done - lookup,
        extra_s=end - done,
        archive_control_s=final - end,
    )


def emit(pin):
    clock = c.start()
    files, model, prev = pins(pin)
    rows = lists(model)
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
        fit=pin,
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
    files, model, _ = pins(r["fit"])
    if r["bindings"] != files or set(r["files"]) != set(FILES):
        raise ValueError("Missing binding")
    for name, h in r["files"].items():
        c.check(DEST / name, h)
    return r, model


if __name__ == "__main__":
    emit(*sys.argv[1:])
