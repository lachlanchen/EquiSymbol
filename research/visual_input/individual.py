"""Re-execute selected questions as ordinary single requests at the visual API."""

from __future__ import annotations

from collections import Counter
from tempfile import TemporaryDirectory
import statistics
import sys
from time import perf_counter
from zipfile import ZipFile

import cv2
import torch

from equisymbol.visual_dialogue import (
    volume,
    exchange,
    runtime,
    surface,
    reference_book,
)
from research.visual_retention import collect
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import projection as proj
from .projection import c, s, r, device, E, W, R

DIR = W / "individual"
OUT = E / "individual.json"
FIVE = ("text", "native", "eqg", "image", "positioned")


def edits(pin):
    first = []
    for line in c.check(E / "edits.md", pin).read_text().splitlines():
        if " → " not in line or not line.startswith("|"):
            continue
        _, text, delta, _, _ = line.split("|")
        old, new = delta.strip().split(" → ")
        text = text.strip()
        assert len(old) == len(new) == 1 and text.count(old) == 1
        pos = text.index(old)
        orig = r.take(text)
        changed = r.restore(orig.assets()).replace(pos, r.spelled(new).cells[0])
        assert changed.glyphs.cells[pos] != orig.glyphs.cells[pos]
        assert (
            sum(
                x != y
                for x, y in zip(changed.glyphs.cells, orig.glyphs.cells, strict=True)
            )
            == 1
        )
        first.append((orig, changed))
    assert len(first) == 4
    return first


def draw():
    with reference_book.open_book() as book:
        page = book.lookup("水")
        slot = next(pic for pic in volume.pictures(page) if pic["stage"] == "oracle")
        raw = book.picture(slot)
        return c.digest(raw), r.Glyph.from_image(r.ink.photo(raw))


def roster(panel):
    cases = [
        r
        for task in s.LIMIT
        for r in [x for x in panel if x["task"] == task and x["png"]][:4]
    ]
    assert Counter(r["task"] for r in cases) == {k: 4 for k in s.LIMIT}
    return cases


def generate(model, src, limit, base, name):
    clocks = []

    def callback(t, stroke):
        # At this instant the next feedback address has not been consumed.
        if not clocks:
            clocks.append(device.tick())

    t = device.tick()
    y = r.ask(model, src, limit=limit, before_feedback=callback)
    finish = device.tick()
    record, assets = y.export(model)
    exchange.save(base / name, record, assets)
    assert r.opaque(assets["answer.eqg"]) == y.glyphs.ink
    assert r.folder(base / name / "question") == y.question
    packet = assets["answer.eqg"]
    answer = y.result.answer
    stats = dict(
        name=name,
        run_s=finish - t,
        first_s=clocks[0] - t,
        files_s=perf_counter() - finish,
        lexical=y.lexical,
        inputs=y.question.inspect(),
        request=y.question.glyphs.fingerprint,
        positions=record["prompt_positions"],
        feedback=c.digest(c.orjson.dumps(answer.feedback)),
        decisions=len(answer.feedback),
        marks=c.digest(assets["decisions.eqg"]),
        visible=y.glyphs.ink.fingerprint,
        packet=c.digest(packet),
        record=c.sha(base / name / "reply.json"),
        stop=answer.stop,
        complete=answer.complete,
    )
    return stats, y.question


def variants(model, x, z, root):
    raw = z.read(x["png"] + ".png")
    assert c.digest(raw) == x["png"]
    q = x["text"]
    results = {}
    for k in FIVE:
        if k == "text":
            src = q
        elif k == "native":
            src = proj.ids(q, k)
        elif k == "eqg":
            src = r.folder(root / f"case-{x['i']}-text" / "question")
        elif k == "image":
            src = raw
        else:
            src = r.folder(root / f"case-{x['i']}-image" / "question")
        results[k], visible = generate(
            model, src, x["limit"], root, f"case-{x['i']}-{k}"
        )
        if k in ("image", "positioned"):
            assert r.ink.visual_hash(visible.picture()) == x["visual"]
        else:
            assert visible.spelling() == q
    return dict(i=x["i"], task=x["task"], outputs=results)


def collect_all(model, selected, archive, edits_pin, root):
    rows = []
    with ZipFile(archive) as z:
        for x in selected:
            row = variants(model, x, z, root)
            rows.append(row)
            print("processed", len(rows), x["task"], flush=True)
    toggles = edits(edits_pin)
    replies = []
    for j, pair in enumerate(toggles):
        for u, q in enumerate(pair):
            response, _ = generate(
                model, r.restore(q.assets()), 64, root, f"edit-{j}-{u}"
            )
            replies.append(dict(pair=j, variant=u, **response))
    digest, picture = draw()
    # Find the changed position using only the two streams, before looking at answers.
    first, second = toggles[-1]
    (pos,) = tuple(
        i
        for i, (a, b) in enumerate(
            zip(first.glyphs.cells, second.glyphs.cells, strict=True)
        )
        if a != b
    )
    original = first.replace(pos, picture)
    item, recovered = generate(model, r.restore(original.assets()), 64, root, "insert")
    exact = (
        not item["lexical"]
        and recovered.glyphs.cells[pos] == picture
        and recovered.spelling() is None
    )
    return dict(
        individual=rows,
        edits=replies,
        insertion=dict(
            raw=digest,
            original=picture.digest,
            position=pos,
            verified=exact,
            output=item,
        ),
    )


def run(projection, grade, paired):
    t = c.start()
    cv2.setNumThreads(1)
    if OUT.exists() or DIR.exists():
        raise FileExistsError(DIR)
    a, _ = proj.closed(projection)
    basis = c.read(s.E / "result.json", grade)
    c.verify(basis["bindings"])
    prior = c.read(s.E / "freeze.json", basis["freeze"])
    assert prior["src"] == a["src"]
    src, archive = s.restore(a["src"])
    key, _ = collect.checked("predict", prior["arms"]["predict"])
    scenes = roster(src)
    files = {
        str(proj.OUT): projection,
        str(s.E / "result.json"): grade,
        str(E / "edits.md"): paired,
        **c.pins(
            [
                R / "individual.py",
                c.M / "volume.py",
                c.M / "reference_book.py",
                c.M / "characters.py",
                c.M / "runtime.py",
                s.C / "collect.py",
                "radial/stream_shelf.py",
            ]
        ),
    }
    c.verify(files)
    with TemporaryDirectory(dir=W) as area:
        root = proj.Path(area) / "all"
        root.mkdir()
        with job(0.78) as run:
            assert tuple(run.gpus) == (0,)
            initial = energy(run.gpus)
            start = device.tick()
            model = runtime.load("predict", device=run.device, expected=key["weights"])
            surface.partner()
            assert model.about["base"] == key["gpu"]["base"]["sha256"]
            elapsed = device.tick() - start
            result = collect_all(model, scenes, archive, paired, root)
            done = device.tick()
            final = energy(run.gpus)
            gpu = dict(
                device=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated(),
                all_s=done - start,
                load_s=elapsed,
                initial=initial,
                final=final,
                joules=device.difference(initial, final),
            )
            if gpu["peak"] > 19 << 30:
                raise ValueError("Allocation exceeded")
            by = {
                k: statistics.median(
                    row["outputs"][k]["run_s"] for row in result["individual"]
                )
                for k in FIVE
            }
        c.verify(files)
        root.rename(DIR)
    body = dict(
        bindings=files,
        projection=projection,
        retention=grade,
        gpu=gpu,
        model=model.about,
        median_s=by,
        cost=c.cost(t),
        **result,
    )
    print("complete", c.save(OUT, body), body["cost"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
