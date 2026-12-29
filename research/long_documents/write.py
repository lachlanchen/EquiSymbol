"""One complete greedy answer per observed (question, page pixels) pair."""

import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import json
import torch
from equisymbol.document_eye import session, library
from research.document_eye import package
from research.document_eye.study import s
from research.reading_paths.write import COMPANION
from research.reading_shelf import study as v
from research.reading_library import desk
from . import rank, study as d
from .study import c

STAGE = "write"
FILES = (
    d.R / "write.py",
    d.R / "rank.py",
    d.R / "native.py",
    d.R / "encode.py",
    d.path("rank"),
    d.path("native"),
    d.path("reservation"),
    d.path("vectors"),
    "research/reading_paths/write.py",
    *COMPANION,
)


def inputs(pin):
    order = d.read("rank", pin)
    vectors, owner, original, roster, documents = rank.inputs(order["vectors"])
    assert (
        owner["reservation"] == order["reservation"]
        and vectors["native"] == order["native"]
    )
    tasks = d.rows(order, rank.RANKINGS)
    locations = d.rows(original, d.LOCATIONS)
    rows = {r["row"]: r for r in tasks}
    addresses = {r["row"]: r for r in locations}
    assert (
        rows.keys() == addresses.keys()
        and len(rows) == len(tasks) == len(locations) == original["requests"]
    )
    return owner, original, roster, documents, rows, addresses


def selection(q, entry, index, key):
    group = entry["group"]
    assert (
        group == index["group"] == key["group"]
        and q["row"] == index["row"] == key["row"]
    )
    n = entry["count"]
    assert n >= 2 and index["query"] == q["ink"]
    for ref in index["results"].values():
        assert sorted(ref["order"]) == list(range(1, n + 1))
    given = key["index"]
    assert key["valid"] == (1 <= given <= n)
    chosen = {k: index["results"][k]["order"][0] for k in d.METHODS}
    if key["valid"]:
        chosen.update(given=given, displaced=1 + (given - 1 + n // 2) % n)
    return chosen


def collect(stream, app, volume, entry, rows, locations, bindings, pin):
    cards = []
    with ZipFile(stream, "w") as bank:
        for q in entry["questions"]:
            i = q["row"]
            requested = selection(q, entry, rows[i], locations[i])
            replies = {}
            for index in requested.values():
                image = volume.identities[index - 1]
                if image in replies:
                    continue
                item = desk.emit(app, volume, q["text"], index, i, bank, False)
                assert (
                    item["record"]["question"] == q["ink"]
                    and item["source"] == image == item["record"]["view"]
                )
                replies[image] = item
            cards.append(dict(row=i, requested=requested, pixels=replies))
        bank.writestr(
            ZipInfo("records.json"),
            json.dumps(
                dict(
                    rank=pin,
                    bindings=bindings,
                    group=entry["group"],
                    invocation=c.cost(c.timeline())["invocation"],
                    cards=cards,
                ),
                allow_nan=False,
            ).encode(),
        )


def name(g):
    return f"answers/volume-{g:03d}.zip"


def read(bank, bind, pin, g):
    record = json.loads(bank.read("records.json"))
    assert record["rank"] == pin and record["bindings"] == bind and record["group"] == g
    return record


def main(pin):
    tick, bound = d.begin(STAGE, *FILES, *package.contract(), gpu=True)
    owner, roster, sources, documents, rows, locations = inputs(pin)
    folder = d.W / "answers"
    folder.mkdir(mode=0o700, exist_ok=True)
    assert not folder.is_symlink() and not folder.stat().st_mode & 0o077
    assert not torch.cuda.is_initialized()
    torch.set_float32_matmul_precision("highest")
    before = s.energy()
    started = perf_counter()
    time = []
    restore = 0.0
    files = {}
    invocations = set()
    actual = logical = 0
    with session.open_reader(writer=True, pin=owner["reader"]) as app:
        metadata = app.about
        ready = perf_counter()
        for g, (entry, book) in enumerate(zip(sources, documents, strict=True)):
            where = name(g)
            path = d.W / where
            if not path.exists():
                t = perf_counter()
                volume = library.Volume.open(
                    app.eye, d.document(entry), cache=d.file(owner, book["name"])
                )
                assert (
                    volume.directory["restored"]
                    and list(volume.identities) == book["images"]
                )
                restore += perf_counter() - t
                c.install(
                    path,
                    lambda out: collect(
                        out, app, volume, entry, rows, locations, bound, pin
                    ),
                )
                del volume
            files[where] = c.sha(path)
            with ZipFile(path) as bank:
                batch = read(bank, bound, pin, g)
                assert len(batch["cards"]) == len(entry["questions"])
                invocations.add(batch["invocation"])
                for card in batch["cards"]:
                    actual += len(card["pixels"])
                    logical += len(card["requested"])
                    time.extend(card["pixels"].values())
            print(g + 1, logical, actual, round(perf_counter() - ready, 1), flush=True)
        measured = s.measure(before)
    assert (
        actual == len(time)
        and logical == len(d.ALL) * roster["requests"] - 2 * roster["invalid"]
    )
    d.publish(
        STAGE,
        tick,
        bound,
        rank=pin,
        model=metadata,
        logical=logical,
        actual=actual,
        files=files,
        invocations=len(invocations),
        load_s=ready - started,
        restore_s=restore,
        emission=v.timing(time),
        measured=measured,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
