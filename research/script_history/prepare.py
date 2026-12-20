"""Build one set of photographed history questions for both learning conditions."""

from functools import lru_cache
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from collections import Counter
from equisymbol.visual_dialogue import columns, volume as v, prompt
from research.visual_dialogue import common as c, prepare as views
from research.visual_library import prepare as old_cache
from . import pages as p, choose as d

CACHE = Path.home() / ".cache/equisymbol/script-history"
LOCATION = CACHE / "inputs"
LABEL = d.E / "planes.json"
PRIOR = "5ebd1be7dc0082393ecffc62f4312d7ddb0915d4e9e305411e75aaea16e0861b"
METHOD = "1497f33cfcad062492d0563861835e376276c38728b3a4b6a3af75afc5c7f294"
ARMS = ("whole", "remove")


def pins(pin):
    if c.read(d.SOURCE, pin)["bindings"] != d.pins():
        raise ValueError("Different source enrollment")
    files = {
        **old_cache.pins(d.LIB),
        **d.pins(),
        str(d.SOURCE): pin,
        str(d.E / "method.md"): METHOD,
        str(old_cache.LABEL): PRIOR,
        **c.pins([d.R / "prepare.py", d.old.R / "prepare.py"]),
    }
    c.verify(files)
    return files


def history(index, r, table, bank, digits, title):
    key = r["rank"]
    first = bool(p.pick("first/" + key, 2))
    chinese = bool(p.pick("lang/" + key, 2))
    for j in range(2):
        rev = first ^ bool(j)
        lang = "zh" if chinese ^ bool(j) else "en"
        text = p.ask(r["title"], key, lang, rev, False)
        damage = (
            p.pick(f"image/{j}/{key}", 32)
            if p.pick(f"degrade/{j}/{key}", 4) == 0
            else 0
        )
        pq = bank.plane(
            d.old.student_photo(dict(text=text, serif=False, damage=damage)), prompt.ASK
        )
        meta = dict(index=index, j=j, pool="new", rank=key, lang=lang, reverse=rev)
        yield (
            dict(**meta, count=0, y=title, **bank.turn(columns.parts(False), [pq])),
            None,
        )

        def local(book):
            pp = bank.plane(book.render()[0], prompt.PAGE)
            indices = p.positions(book, rev)
            physical = tuple(book.rows[k - 1].ink for k in indices)
            if physical:
                carrier, back = book.transmit(physical)
                if tuple(indices) != back or carrier.ink.cells != physical:
                    raise ValueError("Incorrect action feedback")
            y = [digits[k] for k in (*indices, book.receive(None))]
            return dict(
                **meta,
                count=len(book.rows),
                y=y,
                **bank.turn(columns.parts(True), [pp, pq]),
            )

        if j:
            yield local(p.study(table, key, False)), local(p.study(table, key, True))
        else:
            yield local(table), None


def project(book, prior, bank, digits):
    changes = []
    practice = []
    old = d.old.source(d.LIB, "fit")
    assert len(prior.turns) == len(old) * 4 == 16384
    for i, r in enumerate(old):
        k = 4 * i + 2 * p.pick("replay/" + r["rank"], 2)
        replay = prior.turns[k : k + 2]
        assert all(t["rank"] == r["rank"] and t["index"] == i for t in replay)
        practice.extend(k + j for j in range(2))
        if r["pool"] != "sign":
            continue
        page = book.lookup(r["title"])
        table, omitted = v.table(book, page)
        if (
            [s.ink.digest for s in table.rows] != r["rows"]
            or page.group != r["family"]
            or omitted != r["omitted"]
        ):
            raise ValueError("Changed training entry")
        if len(p.slots(table)) > 6 or len(p.slots(table)) < 2:
            raise ValueError("Invalid drawing count")
        for a, b in history(i, r, table, bank, digits, replay[0]["y"]):
            if b is not None:
                assert a["planes"][1] == b["planes"][1] and a["count"] > b["count"] > 0
                assert len(a["y"]) - len(b["y"]) == a["count"] - b["count"]
            changes.append((a, b))
        if len(changes) % 1024 == 0:
            print("new passes", len(changes), bank.fp.tell(), flush=True)
    assert len(practice) == len(changes) == 8192
    return changes, practice


def combine(pairs, replay, earlier, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    items = [(b if arm == "remove" and b else a) for a, b in pairs]
    items.extend(dict(**earlier.turns[k], earlier=True) for k in replay)
    assert len(items) == 16384
    return items


def describe(turns):
    return dict(
        **old_cache.describe(turns),
        history=Counter(
            str(len(r["y"]) - 1) for r in turns if r["count"] and r["pool"] == "new"
        ),
    )


def build(pin):
    clock = c.start()
    if LOCATION.exists() or LABEL.exists():
        raise FileExistsError(LOCATION)
    files = pins(pin)
    proc = views.processor()
    views.address(proc)
    digits = columns.digits(proc.tokenizer)
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as tmp, old_cache.Data(PRIOR) as prior:
        out = Path(tmp) / "images"
        out.mkdir()
        assert list(prior.digits) == list(digits)
        with v.library() as book, (out / "surfaces").open("xb") as stream:
            bank = views.Store(proc, stream)
            pairs, replay = project(book, prior, bank, digits)
            size = dict(stored=stream.tell(), raw=bank.raw, distinct=len(bank.catalog))
        records = {arm: describe(combine(pairs, replay, prior, arm)) for arm in ARMS}
        assert records["whole"]["title"] == records["remove"]["title"]
        seals = {
            "surfaces": c.sha(out / "surfaces"),
            "pairs.jsonl.gz": c.rows(out / "pairs.jsonl.gz", pairs),
            "replay.jsonl.gz": c.rows(out / "replay.jsonl.gz", replay),
        }
        c.verify(files)
        out.rename(LOCATION)
    body = dict(
        source=pin,
        bindings=files,
        files=seals,
        counts=records,
        storage=size,
        digits=digits,
        cost=c.cost(clock),
    )
    print("complete", c.save(LABEL, body), records, size, body["cost"], flush=True)


class Data(views.Planes):
    def __init__(self, pin, arm):
        self.meta = c.read(LABEL, pin)
        if self.meta["bindings"] != pins(self.meta["source"]):
            raise ValueError("New training source")
        if arm not in ARMS:
            raise ValueError("Unknown history exercise")
        files = self.meta["files"]
        self.digits = tuple(self.meta["digits"])
        self.path = c.check(LOCATION / "surfaces", files["surfaces"])
        self.earlier = old_cache.Data(PRIOR)
        self.fd = None
        self._load = lru_cache(maxsize=12)(self._uncached)
        try:

            def records(k):
                return list(c.consume(LOCATION / k, files[k]))

            self.turns = combine(
                records("pairs.jsonl.gz"), records("replay.jsonl.gz"), self.earlier, arm
            )
            assert self.meta["counts"][arm] == describe(self.turns)
            self.fd = os.open(self.path, os.O_RDONLY)
        except BaseException:
            self.close()
            raise

    def prompt(self, row):
        return self.earlier.prompt(row) if row.get("earlier") else super().prompt(row)

    def close(self):
        self.earlier.close()
        super().close()


if __name__ == "__main__":
    build(*sys.argv[1:])
