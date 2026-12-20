"""One immutable set of prompt planes, teacher lengths and training order."""

from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import numpy as np
from equisymbol.visual_dialogue import ink, prompt, layout
from research.visual_dialogue import prepare, learn, device, blocks
from . import selection as s
from .sources import c, E, C


CACHE = Path.home() / ".cache/equisymbol/visual-prefill"
ROOT = CACHE / "inputs"
FILES = ("turns.jsonl.gz", "surfaces", "evaluation.jsonl.gz", "photographs.zip")
VIEWS = ("plain", "tilted")
TRIAL = "repeated"


def plan(turns):
    """Precompute the same microbatches for cache, regular and predictive runs."""
    if len(turns) % 16 or not turns:
        raise ValueError("Expected complete batches")
    sizes = [learn.size([v]) for v in turns]
    rng = np.random.Generator(np.random.PCG64(s.learn.SEED))
    permutation = rng.permutation(len(turns)).tolist()
    batches = []
    for j in range(0, len(turns), 256):
        window = sorted(permutation[j : j + 256], key=lambda i: sizes[i].width)
        for k in range(0, len(window), 16):
            micro = []
            group = []
            height = actions = 0
            for key in window[k : k + 16]:
                t = sizes[key]
                width = max(t.width, t.teacher)
                if width > 4096 or t.scores > 384:
                    raise ValueError("Oversize example")
                if (len(group) + 1) * max(
                    width, height
                ) > 4096 or actions + t.scores > 384:
                    micro.append(group)
                    group = []
                    actions = height = 0
                group.append(key)
                height = max(height, width)
                actions += t.scores
            batches.append(micro + [group])
    assert sorted(i for batch in batches for group in batch for i in group) == list(
        range(len(turns))
    )
    return [batches[i] for i in rng.permutation(len(batches))]


def epochs(steps):
    if steps % blocks.STRIDE:
        raise ValueError("Need complete activation shards")
    shuffle = np.random.Generator(np.random.PCG64(s.learn.SEED + 1))
    return [
        list(range(steps)),
        [
            int(i) + j
            for i in shuffle.permutation(list(range(0, steps, blocks.STRIDE)))
            for j in range(blocks.STRIDE)
        ],
    ]


def training(store, rows):
    for i, r in enumerate(rows):
        q = r["text"]
        plane = store.plane(
            ink.snapshot(q, serif=r["serif"], damage=r["damage"]), prompt.ASK
        )
        spoken = store.turn([q], [])
        assert spoken["ids"] == tuple(r["typed"])
        student = store.turn(prompt.roles(q, False, True), [plane])
        if len(student["ids"]) + len(r["y"]) - 1 > prompt.MAX_PREFIX:
            raise ValueError("Oversize answer")
        yield dict(
            row=i,
            part=r["part"],
            id=r["id"],
            student=student,
            teacher=spoken,
            anchors=r["anchors"],
            y=r["y"],
        )


def held(records, prior):
    for r in records:
        for view in VIEWS:
            photo = layout.png(
                ink.snapshot(
                    r["text"],
                    serif=view == VIEWS[1],
                    damage=r["damage"] if view == VIEWS[1] else 0,
                )
            )
            yield view, r, photo
    _, images = s.earlier.prior.restore(s.old.REPEATED)
    with ZipFile(images) as bank:
        for r in prior:
            photo = bank.read(r["photo"] + ".png")
            assert c.digest(photo) == r["photo"]
            yield TRIAL, r, photo


def evaluation(proc, records, prior, dst):
    seen = set()
    for j, (view, r, photo) in enumerate(held(records, prior)):
        sig = c.digest(photo)
        if sig not in seen:
            dst.writestr(ZipInfo(sig + ".png"), photo)
        seen.add(sig)
        picture = prompt.request(proc, photo)
        yield dict(
            i=j,
            source=r["i"],
            uid=r["id"] + "/" + view,
            id=r["id"],
            view=view,
            group=r["group"],
            limit=r["limit"],
            masked=r.get("masked"),
            png=sig,
            prompt=s.earlier.prior.info(picture),
            positions=len(picture.ids),
        )


def project(pin):
    tick = c.start()
    path = E / "projection.json"
    if ROOT.exists() or path.exists():
        raise FileExistsError(ROOT)
    train = s.rows(pin, "train")
    tests = s.rows(pin, "questions")
    repeats = s.earlier.roster(s.IMAGES, s.earlier.AGAIN)
    refs = {
        **c.read(E / "selection.json", pin)["bindings"],
        str(E / "selection.json"): pin,
        **c.pins(
            [
                C / "project.py",
                *device.DEVICE_CODE,
                c.R / "blocks.py",
                c.R / "learn.py",
                c.M / "layout.py",
                s.earlier.prior.C / "selection.py",
            ]
        ),
    }
    proc = device.pp.processor()
    prepare.address(proc)
    CACHE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=CACHE) as folder:
        root = Path(folder) / "inputs"
        root.mkdir()
        with (root / FILES[1]).open("xb") as f:
            store = prepare.Store(proc, f)
            turns = []
            for i, r in enumerate(training(store, train)):
                turns.append(r)
                if (i + 1) % 512 == 0:
                    print(
                        "images",
                        i + 1,
                        f.tell(),
                        round(c.cost(tick)["wall_s"], 2),
                        flush=True,
                    )
        c.rows(root / FILES[0], turns)
        schedule = plan(turns)
        summary = learn.summary(turns, schedule)
        assert summary["steps"] == 1024
        assert summary["responses"] == c.read(E / "selection.json", pin)["answers"]
        assert len(store.catalog) == len(
            {r["student"]["planes"][0]["rgb"] for r in turns}
        )
        with ZipFile(root / FILES[3], "x") as photos:
            panel = list(evaluation(proc, tests, repeats, photos))
        assert (
            len(panel)
            == 2 * len(tests) + len(repeats)
            == len({x["uid"] for x in panel})
        )
        c.rows(root / FILES[2], panel)
        refs[str(s.earlier.prior.E / "sources.json")] = s.old.REPEATED
        c.verify(refs)
        details = dict(
            bindings=refs,
            selection=pin,
            order=summary,
            epoch_order=c.digest(c.orjson.dumps(epochs(len(schedule)))),
            train_photos=len(store.catalog),
            test_photos=len(set(r["png"] for r in panel)),
            counts=Counter(x["group"] for x in panel),
            files={f: c.sha(root / f) for f in FILES},
            bytes={f: (root / f).stat().st_size for f in FILES},
            order_id=blocks.manifest(0, schedule),
        )
        root.rename(ROOT)
    print(
        "projected",
        c.save(path, dict(**details, cost=c.cost(tick))),
        summary,
        flush=True,
    )


def meta(pin):
    details = c.read(E / "projection.json", pin)
    c.verify(details["bindings"])
    return details


def panel(pin):
    record = meta(pin)
    return (
        list(c.consume(ROOT / FILES[2], record["files"][FILES[2]])),
        c.check(ROOT / FILES[3], record["files"][FILES[3]]),
    )


class Cache(prepare.Planes):
    def __init__(self, pin):
        self.meta = meta(pin)
        self.turns = list(c.consume(ROOT / FILES[0], self.meta["files"][FILES[0]]))
        self.schedule = plan(self.turns)
        assert blocks.manifest(0, self.schedule) == self.meta["order_id"]
        assert (
            c.digest(c.orjson.dumps(epochs(len(self.schedule))))
            == self.meta["epoch_order"]
        )
        self.path = c.check(ROOT / FILES[1], self.meta["files"][FILES[1]])
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=16)(self._uncached)


if __name__ == "__main__":
    project(*sys.argv[1:])
