"""Make the four paths from visible marks. Store only input planes on evaluation."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import numpy as np
from equisymbol.visual_dialogue import ink, prompt, layout
from research.visual_dialogue import common as c, learn, device, prepare, blocks
from research.visual_retention import selection as v
from . import cases as s
from .sources import E, C


CACHE = prepare.CACHE.parent / "parallel-reading"
ROOT = CACHE / "inputs"
FILE = ("turns.jsonl.gz", "surfaces", "held.jsonl.gz", "images.zip")
CHOICE = "90a5a9c8d5b0942f73f1585b7002efba1c7b9aafd04378e985fa60d72ef462ad"
STYLE = 7
MIX = 16
LARGE = 4096
MAX_CHOICES = 384


def training_turns(store, rows):
    for i, r in enumerate(rows):
        pen = int(s.rank("print", r["id"]), 16)
        damage = 0 if pen % 3 else 1 + pen % 12
        face = bool((pen // 17) % 2)
        for j, text in enumerate(r["requests"]):
            y = r["y"][j]
            image = ink.snapshot(text, serif=face, damage=damage)
            projected = store.plane(image, prompt.ASK)
            for k, kind in enumerate(s.VIEWS):
                camera = kind == "picture"
                msg = store.turn(
                    prompt.roles(text, False, camera), [projected] if camera else []
                )
                if not camera:
                    assert tuple(msg["ids"]) == tuple(
                        prompt.request(store.proc, text, as_picture=False).ids
                    )
                if len(msg["ids"]) + len(y) - 1 > prompt.MAX_PREFIX:
                    raise ValueError("Oversize request")
                # Existing block metadata measures a peer width. Store the typed prompt
                # for that measurement. The new loss uses no teacher vectors.
                if not camera:
                    typed = msg
                yield dict(
                    row=4 * i + 2 * j + k,
                    group=i,
                    part=r["task"],
                    form=s.OPTIONS[j],
                    view=kind,
                    student=msg,
                    teacher=typed,
                    branch=r["branch"],
                    y=y,
                )


def evaluation(rows, proc, archive):
    seen = set()
    for i, r in enumerate(rows):
        for j, text in enumerate(r["requests"]):
            views = dict(typed=v.info(v.present(proc, text, "typed")), picture=None)
            h = None
            if ink.supported(prompt.drawable(text), serif=True):
                picture = ink.snapshot(prompt.drawable(text), serif=True, damage=STYLE)
                png = layout.png(picture)
                h = c.digest(png)
                if h not in seen:
                    archive.writestr(ZipInfo(h + ".png"), png)
                    seen.add(h)
                views["picture"] = v.info(v.present(proc, text, "picture", png))
            yield dict(
                i=i * 2 + j,
                id=r["id"] + "/" + s.OPTIONS[j],
                parent=r["id"],
                part=r["part"],
                form=s.OPTIONS[j],
                task=r["task"],
                text=text,
                wording=c.digest(text),
                limit=s.LIMIT[r["task"]][j],
                png=h,
                views=views,
            )


def micro(data, problems, limit=LARGE, targets=MAX_CHOICES):
    opened = []
    result = []
    for p in problems:
        quartet = list(range(4 * p, 4 * p + 4))

        def ok(ids):
            s = learn.size([data[i] for i in ids])
            return s.width * len(ids) <= limit and s.scores <= targets

        if not ok(quartet):
            raise ValueError("A whole problem must fit")
        if opened and not ok(opened + quartet):
            result.append(opened)
            opened = []
        opened.extend(quartet)
    if opened:
        result.append(opened)
    return result


def plan(turns, limit=LARGE, targets=MAX_CHOICES):
    if not turns or len(turns) % MIX:
        raise ValueError("Need a complete update")
    sizes = []
    for j in range(0, len(turns), 4):
        z = turns[j : j + 4]
        assert all(x["row"] == i and x["group"] == j // 4 for i, x in enumerate(z, j))
        assert [x["view"] for x in z] == list(s.VIEWS) * 2
        assert [x["form"] for x in z] == [v for v in s.OPTIONS for _ in s.VIEWS]
        assert z[0]["y"] == z[1]["y"] and z[2]["y"] == z[3]["y"]
        f = s.fork(z[0]["y"], z[2]["y"])
        assert all(x["branch"] == f for x in z)
        sizes.append(learn.size(z).width)
    gen = np.random.Generator(np.random.PCG64(s.SEED))
    order = gen.permutation(len(sizes)).tolist()
    steps = []
    for k in range(0, len(order), 128):
        window = sorted(order[k : k + 128], key=lambda n: sizes[n])
        steps.extend(
            micro(turns, window[u : u + 4], limit, targets)
            for u in range(0, len(window), 4)
        )
    result = [steps[i] for i in gen.permutation(len(steps))]
    assert sorted(k for rows in result for q in rows for k in q) == list(
        range(len(turns))
    )
    return result


def run(pin):
    tick = c.start()
    if pin != CHOICE:
        raise ValueError("Unexpected selection")
    if ROOT.exists() or (E / "projection.json").exists():
        raise FileExistsError(ROOT)
    train, tests, _ = s.load(pin)
    refs = {
        **c.pins(
            [
                C / "project.py",
                C / "cases.py",
                v.C / "selection.py",
                *prepare.CODE,
                *device.DEVICE_CODE,
                c.R / "learn.py",
                c.R / "blocks.py",
            ]
        ),
        str(E / "selection.json"): pin,
    }
    proc = device.pp.processor()
    CACHE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=CACHE) as tmp:
        base = Path(tmp) / "inputs"
        base.mkdir()
        with (base / FILE[1]).open("xb") as out:
            store = prepare.Store(proc, out)
            turns = list(training_turns(store, train))
            assert len(turns) == 4 * len(train)
            c.rows(base / FILE[0], turns)
            schedule = plan(turns)
            details = learn.summary(turns, schedule)
            print("training", details, flush=True)
        with ZipFile(base / FILE[3], "x") as z:
            panel = list(evaluation(tests, proc, z))
            assert len(panel) == len(tests) * 2 and len(
                {x["id"] for x in panel}
            ) == len(panel)
            c.rows(base / FILE[2], panel)
            missing = Counter(x["part"] for x in panel if not x["png"])
            tests_n = len(z.infolist())
        files = {key: c.sha(base / key) for key in FILE}
        result = dict(
            bindings=refs,
            selection=pin,
            files=files,
            order=details,
            training_images=len(store.catalog),
            training_bytes=(base / FILE[1]).stat().st_size,
            held_text=len(panel),
            held_presentations=2 * len(panel) - sum(missing.values()),
            held_distinct_png=tests_n,
            held_missing=missing,
            limits=[LARGE, MAX_CHOICES],
            order_id=blocks.manifest(0, schedule),
            cost=c.cost(tick),
        )
        c.verify(refs)
        base.rename(ROOT)
    print(
        "sealed",
        c.save(E / "projection.json", result),
        result["held_presentations"],
        missing,
        flush=True,
    )


def meta(pin):
    if not pin:
        raise ValueError("Expected a projection digest")
    record = c.read(E / "projection.json", pin)
    c.verify(record["bindings"])
    assert record["selection"] == CHOICE
    return record


def panel(pin):
    info = meta(pin)
    records = list(c.consume(ROOT / FILE[2], info["files"][FILE[2]]))
    assert len(records) == info["held_text"]
    return records, c.check(ROOT / FILE[3], info["files"][FILE[3]])


class Cache(prepare.Planes):
    def __init__(self, pin):
        self.meta = meta(pin)
        self.turns = list(c.consume(ROOT / FILE[0], self.meta["files"][FILE[0]]))
        self.schedule = plan(self.turns, *self.meta["limits"])
        assert self.meta["order_id"] == blocks.manifest(0, self.schedule)
        self.path = c.check(ROOT / FILE[1], self.meta["files"][FILE[1]])
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=16)(self._uncached)


if __name__ == "__main__":
    run(*sys.argv[1:])
