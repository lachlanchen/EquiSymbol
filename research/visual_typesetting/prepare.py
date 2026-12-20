"""Reuse intact book and mixed-question tensors. Render only missing-field views."""

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
import os
import sys
from equisymbol.visual_dialogue import volume, columns, prompt, letterpress as lp
from research.visual_dialogue import common as c, prepare as views
from research.inline_glyphs import prepare as old
from . import choose as d


SOURCE = "feed292f5b5e46d7ca7e18741ccfad8aacecd0a17f32cd2b65c0fc7c0a937981"
METHOD = "3c9e1be6fc422672debec08a149019e6db8a6c67cc05e0f47f90db65c4a1bd38"
PRIOR = "c1b5ac328beefa576c93308946e4d35c18a92e92711e43ee4cbc19a56ddf58ef"
LOCATION = Path.home() / ".cache/equisymbol/visual-typesetting"
LABEL = d.E / "planes.json"
ARMS = ("repetition", "omission")


def pins():
    meta = c.read(d.SOURCE, SOURCE)
    if meta["bindings"] != d.pins():
        raise ValueError("Source changed")
    files = {
        **meta["bindings"],
        **old.pins(d.START),
        str(d.SOURCE): SOURCE,
        str(d.E / "method.md"): METHOD,
        str(old.LABEL): PRIOR,
        **c.pins([c.M / "letterpress.py", d.P / "prepare.py"]),
    }
    c.verify(files)
    return files


def output(table, tray, parts, digits):
    rows = []
    flags = []
    for piece in parts:
        j = piece["address"]
        item = table.rows[j - 1]
        assert item.field == piece["field"] and item.ink.digest == piece["mark"]
        cells = not piece["picture"]
        visible = tray.emit(j, cells)
        assert tray.receive(visible) == (j, cells)
        assert piece["text"] == (item.reading if cells else None)
        flags.append(int(cells) if tray.types[j - 1] is not None else -1)
        rows.append(digits[j])
    assert 0 < len(rows) < columns.MAX_ROWS
    return dict(y=rows + [digits[0]], flags=flags + [-1])


def pairs(source, prior, book, store, digits):
    for i, row in enumerate(source):
        table, _ = volume.table(book, book.lookup(row["title"]))
        assert row["ordinal"] == i and row["rows"] == [g.ink.digest for g in table.rows]
        tray = lp.Tray.print(table)
        hidden = {}
        for j, q in enumerate(row["questions"]):
            base = prior[i * 4 + j]
            assert (i, j, row["rank"], row["pool"]) == tuple(
                base[k] for k in ("index", "j", "rank", "pool")
            )
            pg, pq = base["planes"]
            assert pg["rgb"] == row["image"] and pq["rgb"] == q["question"]
            both = store.turn(columns.parts(True), [pg, pq])
            remove = d.removal(row, q)
            if remove not in hidden:
                view = d.withdraw(table, remove)
                photo, _ = view.render()
                hidden[remove] = store.plane(photo, prompt.PAGE)
            altered = store.turn(columns.parts(True), [hidden[remove], pq])
            assert pg["rgb"] != hidden[remove]["rgb"]
            yield dict(
                index=i,
                j=j,
                pool=row["pool"],
                count=len(table.rows),
                **output(table, tray, q["pieces"], digits),
                **both,
                omitted=altered,
                remove=remove,
            )
        if i % 256 == 255:
            print("retained", i + 1, store.fp.tell(), flush=True)


def turns(records, arm, digits):
    if arm not in ARMS:
        raise ValueError("Unknown comparison")
    for r in records:
        first = {k: v for k, v in r.items() if k not in ("omitted", "remove")}
        yield dict(first, second=False, altered=False)
        if arm == "omission":
            yield dict(
                first,
                **r["omitted"],
                second=True,
                altered=True,
                count=r["count"] - 1,
                y=[digits[0]],
                flags=[-1],
            )
        else:
            yield dict(first, second=True, altered=False)


def describe(records):
    return dict(
        requests=len(records),
        domains=Counter(x["pool"] for x in records),
        absent=len({x["omitted"]["planes"][0]["rgb"] for x in records}),
        typed=sum(x["flags"].count(1) for x in records),
        whole=sum(len(x["flags"]) - 1 - x["flags"].count(1) for x in records),
        choices=sum(z >= 0 for x in records for z in x["flags"]),
    )


def build(source, method):
    if (source, method) != (SOURCE, METHOD) or LOCATION.exists() or LABEL.exists():
        raise ValueError("Expected the new training projection")
    start = c.start()
    files = pins()
    rows = d.m.source(d.START, "fit")
    assert len(rows) == 3072 and d.m.census(rows) == c.read(d.SOURCE, SOURCE)["fit"]
    proc = views.processor()
    views.address(proc)
    digits = columns.digits(proc.tokenizer)
    with TemporaryDirectory(dir=LOCATION.parent) as tmp, old.Data(PRIOR) as prior:
        dest = Path(tmp) / "inputs"
        dest.mkdir()
        assert len(prior.turns) == 4 * len(rows)
        with volume.library() as book, (dest / "surfaces").open("xb") as data:
            store = views.Store(proc, data)
            items = list(pairs(rows, prior.turns, book, store, digits))
            summary = describe(items)
            assert len(items) == 12288 and summary["absent"] == len(store.catalog)
        hashes = {
            "surfaces": c.sha(dest / "surfaces"),
            "pairs.jsonl.gz": c.rows(dest / "pairs.jsonl.gz", items),
        }
        size = sum(x.stat().st_size for x in dest.iterdir())
        c.verify(files)
        dest.rename(LOCATION)
    receipt = dict(
        bindings=files,
        files=hashes,
        digits=digits,
        storage=size,
        counts=summary,
        cost=c.cost(start),
    )
    print("planes", c.save(LABEL, receipt), size, summary, receipt["cost"])


class Data(views.Planes):
    def __init__(self, pin, arm):
        self.meta = c.read(LABEL, pin)
        if self.meta["bindings"] != pins():
            raise ValueError("Changed training material")
        self.digits = self.meta["digits"]
        files = self.meta["files"]
        data = list(c.consume(LOCATION / "pairs.jsonl.gz", files["pairs.jsonl.gz"]))
        assert describe(data) == self.meta["counts"]
        self.turns = list(turns(data, arm, self.digits))
        self.path = c.check(LOCATION / "surfaces", files["surfaces"])
        self.base = old.Data(PRIOR)
        self._load = lru_cache(maxsize=12)(self._uncached)
        self.fd = os.open(self.path, os.O_RDONLY)

    def prompt(self, row):
        if not row["altered"]:
            return self.base.prompt(row)
        p, q = row["planes"]
        tensors = []
        for src, ref in ((self, p), (self.base, q)):
            f = prompt.Plane(src._load(ref["offset"], ref["size"]), tuple(ref["grid"]))
            if f.length != ref["n"] or f.values.shape != (4 * f.length, 1536):
                raise ValueError("Unexpected plane")
            tensors.append(f)
        return prompt.Prompt(tuple(row["ids"]), tuple(tensors))

    def close(self):
        self.base.close()
        super().close()


if __name__ == "__main__":
    build(*sys.argv[1:])
