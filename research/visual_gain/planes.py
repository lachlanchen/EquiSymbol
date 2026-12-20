"""Turn the two input populations into reproducible, reversible image tensors."""

from collections import Counter
from functools import lru_cache
import os
import sys
from tempfile import TemporaryDirectory
import orjson
from research.visual_dialogue import common as c, prepare as p, responses as r
from equisymbol.visual_dialogue import ink, prompt
from . import roster as q

ROOT = p.CACHE.parent / "visual-gain"
PARTS = ("cal", "wmt23")


def bind(pin):
    paths = {
        **c.common(),
        **c.pins(p.CODE + (q.R / "planes.py", c.R / "responses.py", q.R / "roster.py")),
        str(q.E / "cohort.json"): pin,
    }
    paths[str(p.release.ASSETS)] = p.release.PIN
    for f in c.read(p.release.ASSETS, p.release.PIN)["base"]["files"]:
        if f["file"] != "model.safetensors":
            paths[str(p.release.ROOT / f["file"])] = f["sha256"]
    c.verify(paths)
    return paths


def render(x, bank):
    wmt = x["task"] == "wmt23"
    page = None
    if x.get("file"):
        page = ink.snapshot(c.check(x["file"], x["photo"]).read_bytes())
    elif x.get("page"):
        if wmt:
            page = ink.snapshot(x["page"])
            assert ink.visual_hash(page) == x["page_rgb"]
        else:
            page = ink.snapshot(
                prompt.drawable(x["page"]), serif=x["serif"], damage=x["damage"]
            )
    else:
        assert x["task"] == "dialogue"
    planes = [] if page is None else [bank.plane(page, prompt.PAGE)]
    ask = x["question"]
    if x["picture"]:
        im = ink.snapshot(
            prompt.drawable(ask),
            serif=(x["serif"] if wmt else not x["serif"]),
            damage=x["damage"],
        )
        planes.append(bank.plane(im, prompt.ASK))
    shape = bank.turn(prompt.roles(ask, page is not None, x["picture"]), planes)
    assert 0 < len(shape["ids"]) <= r.MAX_POSITIONS
    return dict(
        index=x["index"],
        id=x["id"],
        page=None if page is None else planes[0]["rgb"],
        limit=x["limit"],
        shape=shape,
    )


def plan(rows):
    todo = sorted(
        range(len(rows)), key=lambda i: (rows[i]["limit"], len(rows[i]["shape"]["ids"]))
    )
    groups = []
    pending = []
    for i in todo:
        assert i == rows[i]["index"]
        row = rows[i]
        width = len(row["shape"]["ids"])
        if not 0 < width <= r.MAX_POSITIONS:
            raise ValueError("Out of range")
        if pending and (
            rows[pending[0]]["limit"] != row["limit"]
            or len(pending) >= r.SLOTS
            or (len(pending) + 1) * width > r.MAX_POSITIONS
        ):
            groups.append(pending)
            pending = []
        pending.append(i)
    if pending:
        groups.append(pending)
    return groups


def prepare(pin):
    begin = c.start()
    bindings = bind(pin)
    proc = p.processor()
    p.address(proc)
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    if ROOT.exists():
        raise FileExistsError(ROOT)
    seen = set()
    out = {}
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        tmp = p.Path(tmp) / "inputs"
        for split in PARTS:
            rows = q.inputs(split, pin)
            dest = tmp / split
            dest.mkdir(parents=True)
            turns = []
            with open(dest / "surfaces", "xb") as fp:
                bank = p.Store(proc, fp)
                for i, x in enumerate(rows):
                    turns.append(render(x, bank))
                    if (i + 1) % 512 == 0:
                        print(split, i + 1, flush=True)
            documents = set(x["page"] for x in turns if x["page"])
            if documents & seen:
                raise ValueError("Repeated visual page")
            seen |= documents
            files = {
                "surfaces": c.sha(dest / "surfaces"),
                "turns.jsonl.gz": c.rows(dest / "turns.jsonl.gz", turns),
            }
            batches = plan(turns)
            out[split] = dict(
                n=len(rows),
                unique_pages=len(documents),
                unique_pixels=len(bank.catalog),
                files=files,
                plan=c.digest(orjson.dumps(batches)),
                sizes=Counter(str(len(x)) for x in batches),
                longest=max(len(x["shape"]["ids"]) for x in turns),
                bytes=(dest / "surfaces").stat().st_size,
            )
        tmp.rename(ROOT)
    proof = dict(cohort=pin, bindings=bindings, parts=out, cost=c.cost(begin))
    print(c.save(q.E / "planes.json", proof), proof["cost"], flush=True)


class Data(p.Planes):
    def __init__(self, part, pin):
        if part not in PARTS:
            raise ValueError("Invalid partition")
        proof = c.read(q.E / "planes.json", pin)
        assert proof["bindings"] == bind(proof["cohort"])
        self.meta = proof["parts"][part]
        self.records = q.inputs(part, proof["cohort"])
        dest = ROOT / part
        files = self.meta["files"]
        self.turns = list(c.consume(dest / "turns.jsonl.gz", files["turns.jsonl.gz"]))
        self.groups = plan(self.turns)
        assert c.digest(orjson.dumps(self.groups)) == self.meta["plan"]
        assert len(self.turns) == len(self.records) == self.meta["n"]
        for i, (x, y) in enumerate(zip(self.turns, self.records, strict=True)):
            assert (
                i == x["index"] == y["index"]
                and x["id"] == y["id"]
                and x["limit"] == y["limit"]
            )
        self.path = c.check(dest / "surfaces", files["surfaces"])
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=12)(self._uncached)

    def row(self, i, j):
        x = self.turns[i]
        return dict(
            id=x["id"],
            row=i,
            group=j,
            limit=x["limit"],
            n=len(x["shape"]["ids"]),
            input=c.digest(orjson.dumps(x["shape"], option=orjson.OPT_SORT_KEYS)),
        )


if __name__ == "__main__":
    prepare(*sys.argv[1:])
