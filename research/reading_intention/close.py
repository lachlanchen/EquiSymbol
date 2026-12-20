"""Issue actual glyph streams for every policy and page control, closing them together."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import torch
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from . import capture as a
from .capture import e, d, p, c

ARMS = ("local", "convolution", *p.ROUTES)
VIEWS = ("clear", "move", "shorter", "empty", "blind")
SEALED = d.E / "freeze.json"
ROOT = d.W / "emissions"
INDEX = "ledger.jsonl.gz"
PACKETS = "responses.zip"


def setting(k):
    if k not in ARMS:
        raise ValueError("Unknown reader")
    return ("convolution" if k == "local" else k), (
        "local" if k == "local" else "checked"
    )


def views(table, rank):
    """Apply page edits only to eligible pages, including when the reader opened a wrong one."""
    if table is None:
        return {}
    if not 3 <= len(d.old.pages.slots(table)) < len(table.rows):
        return {"clear": table, "move": table.rotated(), "blind": table}
    try:
        return d.old.pages.views(table, rank)
    except ValueError as exc:
        if not str(exc).startswith("Repeated historical class"):
            raise
        return {"clear": table, "move": table.rotated(), "blind": table}


class Archive:
    def __init__(self, z):
        self.z = z
        self.seen = set()
        self.hits = 0

    def record(self, answer):
        doc = answer.trace()
        name = doc["payload"] + ".eqg"
        if name not in self.seen:
            self.z.writestr(
                ZipInfo(name), answer.packet.payload, compress_type=ZIP_DEFLATED
            )
            self.seen.add(name)
        self.hits += 1
        return doc


def make(reader, book, rank, title, archive):
    # The title can be wrong. No desired title or class is available at this boundary.
    if title is None:
        return dict(status="no_title", subject=None, views={})
    page, status = e.lookup(book, SimpleNamespace(complete=True, text=title))
    values = {}
    for name, table in views(page, rank).items():
        ob = e.observe(reader, table, hide=name == "blind")
        values[name] = dict(
            labels=ob[2].labels,
            scores=ob[2].values,
            originals=ob[2].originals,
            replies=[archive.record(e.write(table, ob, b)) for b in (False, True)],
        )
    return dict(
        status=status, subject=page.title if page is not None else None, views=values
    )


def bind(pin):
    r, _, t, src, records = a.verify(pin)
    refs = {
        **r["bindings"],
        str(a.DECISIONS): pin,
        str(a.LOG): r["log"],
        **c.pins([d.R / "close.py", "research/script_history/pages.py"]),
    }
    c.verify(refs)
    return refs, t, src, records


def assemble(reader, book, items, rows, archive):
    bindings, streams = [], []
    cached = {}

    def shelf(rank, title):
        key = rank, title
        if key not in cached:
            slot = len(streams)
            result = make(reader, book, rank, title, archive)
            cached[key] = slot
            streams.append(dict(index=slot, rank=rank, query=title, **result))
        return cached[key]

    for rec, x in zip(rows, items, strict=True):
        if x["group"] not in a.ORDERS:
            continue
        key = x["rank"]
        # Open independently predicted titles first. Supply a page only to the named diagnostic.
        choices = {}
        for k in ARMS:
            name, addr = setting(k)
            slot = shelf(key, rec["titles"].get(addr))
            action = rec["actions"][name]
            choices[k] = dict(
                slot=slot,
                asked=action["action"] != "ordinary",
                reverse=action["reverse"],
            )
        observable = shelf(key, x["subject"])
        bindings.append(
            dict(i=x["i"], photo=x["picture"], choices=choices, supplied=observable)
        )
    return bindings, streams


def run(pin):
    start = c.start()
    if SEALED.exists() or ROOT.exists():
        raise FileExistsError(SEALED)
    files, training, src, records = bind(pin)
    torch.set_num_threads(1)
    caption = e.restore()
    with TemporaryDirectory(dir=d.W) as tmp:
        folder = Path(tmp) / "release"
        folder.mkdir()
        with d.v.library() as book, ZipFile(folder / PACKETS, "w") as z:
            archive = Archive(z)
            choices, streams = assemble(caption, book, src, records, archive)
        ids = {
            INDEX: c.rows(folder / INDEX, choices),
            "streams.jsonl.gz": c.rows(folder / "streams.jsonl.gz", streams),
            PACKETS: c.sha(folder / PACKETS),
        }
        c.verify(files)
        folder.rename(ROOT)
    doc = dict(
        routing=pin,
        bindings=files,
        files=ids,
        source=training["source"],
        enrolled=Counter(x["group"] for x in src),
        calls=len(choices),
        issued=archive.hits,
        unique=len(archive.seen),
        lookups=len(streams),
        book=d.v.DIGEST,
        arms=ARMS,
        views=VIEWS,
        cost=c.cost(start),
    )
    print(
        "release",
        c.save(SEALED, doc),
        len(choices),
        archive.hits,
        len(archive.seen),
        flush=True,
    )


def read(packet, archive):
    raw = archive.read(packet["payload"] + ".eqg")
    if c.digest(raw) != packet["payload"] or packet["stop"] != "stop":
        raise ValueError("Mismatched stopped response")
    back = Carrier.receive(lexicon(), raw)
    if back.corrections or [g.digest for g in back.ink.cells] != packet["marks"]:
        raise ValueError("Corrupted response")
    return back.ink


def release(pin):
    info = c.read(SEALED, pin)
    files, t, src, rows = bind(info["routing"])
    if (
        files != info["bindings"]
        or t["source"] != info["source"]
        or list(ARMS) != info["arms"]
        or list(VIEWS) != info["views"]
    ):
        raise ValueError("Stale sequence release")
    streams = list(
        c.consume(ROOT / "streams.jsonl.gz", info["files"]["streams.jsonl.gz"])
    )
    choices = list(c.consume(ROOT / INDEX, info["files"][INDEX]))
    indices = [x["i"] for x in src if x["group"] in a.ORDERS]
    assert len(choices) == info["calls"] and [v["i"] for v in choices] == indices
    assert [i["index"] for i in streams] == list(range(info["lookups"]))
    seen = set()
    hits = 0
    with ZipFile(c.check(ROOT / PACKETS, info["files"][PACKETS])) as z:
        for s in streams:
            for node in s["views"].values():
                assert len(node["replies"]) == 2
                fwd, reverse = node["replies"]
                assert sorted(fwd["marks"]) == sorted(reverse["marks"])
                for seq in node["replies"]:
                    read(seq, z)
                    assert seq["marks"] == [
                        node["originals"][i - 1] for i in seq["rows"]
                    ]
                    assert all(1 <= i <= len(node["originals"]) for i in seq["rows"])
                    hits += 1
                    seen.add(seq["payload"] + ".eqg")
        assert (
            len(seen) == info["unique"] == len(z.namelist())
            and seen == set(z.namelist())
            and info["issued"] == hits
        )
    for b in choices:
        r = rows[b["i"]]
        x = src[b["i"]]
        assert b["photo"] == r["picture"] and set(b["choices"]) == set(ARMS)
        for k in ARMS:
            name, address = setting(k)
            actual = b["choices"][k]
            issued = streams[actual["slot"]]
            assert (
                issued["query"] == r["titles"].get(address)
                and issued["rank"] == x["rank"]
            )
            assert (actual["asked"], actual["reverse"]) == (
                r["actions"][name]["action"] != "ordinary",
                r["actions"][name]["reverse"],
            )
        provided = streams[b["supplied"]]
        assert (
            provided["query"] == x["subject"]
            and provided["rank"] == x["rank"]
            and set(provided["views"]) == set(VIEWS)
        )
    return info, src, rows, choices, streams


if __name__ == "__main__":
    run(*sys.argv[1:])
