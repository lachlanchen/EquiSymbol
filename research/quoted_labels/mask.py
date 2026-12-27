"""Render only the actual responses together with the expected page and question."""

from collections import Counter
import sys
from zipfile import ZipFile
from equisymbol.visual_dialogue import ink
from radial.stream_folio import Folio
from research.visual_dialogue import common as c, responses
from research.open_library import mask as prior
from research.glyph_citations import mask
from . import write, study as s


def packets(z, seen, record, old):
    views = {"previous": old.packet}
    if old.sheet is None:
        assert record["history"] is None and not record["replies"]
        return dict.fromkeys(s.ARMS)
    prefix, _, meta = write.pair(old)
    assert record["history"] == meta
    a, b = (record["replies"][k] for k in s.MODES)
    for k in ("positions", "grid", "ids"):
        assert a[k] == b[k]
    if not len(prefix.ink):
        assert a["words"] == b["words"]
    for k in s.MODES:
        r = record["replies"][k]
        # write.issue fixes the cap at 192 for both views, outside the word archive.
        assert "limit" not in r["words"]
        out = responses.replay(z, dict(r["words"], limit=192), seen)
        packet = write.ev.visible.concatenate(prefix, out.displayed)
        assert (
            packet.payload == z.read(r["packet"] + ".eqg")
            and c.digest(packet.payload) == r["packet"]
        )
        assert packet.ink.cells[: len(prefix.ink)] == prefix.ink.cells
        assert packet.ink.cells[len(prefix.ink) :] == out.displayed.ink.cells
        seen.add(r["packet"])
        views[k] = packet
    return views


def check(run, save=False):
    old = write.old(run["previous"])
    seen = set()
    cards = {}
    choices = []
    total = Counter()
    if save:
        s.CARDS.mkdir()
    with ZipFile(c.check(s.CACHE, run["archive"])) as archive:
        for actual, record in zip(
            write.inputs(old), c.consume(s.RUN, run["outputs"]), strict=True
        ):
            row, i, cell, reply, book = actual
            key = row["rank"]
            assert key == record["rank"] and i == record["question"]
            request = row["questions"][i]
            assert request["photo"] == record["photo"]
            q = ink.snapshot(request["text"])
            assert ink.visual_hash(q) == record["photo"]
            views = packets(archive, seen, record, reply)
            keys = {}
            total["questions"] += 1
            total["written"] += len(record["replies"])
            if row["index"] < 8:
                ref = prior.old.supplied(row, book)[0].render()[0]
                for k, packet in views.items():
                    folio = Folio(()) if packet is None else packet.ink
                    preview = mask.board(q, ref, folio)
                    digest = c.digest(preview)
                    address = c.digest("1200691/" + key + "/" + str(i) + "/" + digest)
                    path = s.CARDS / (address + ".png")
                    assert cards.setdefault(address, (key, i, digest)) == (
                        key,
                        i,
                        digest,
                    )
                    if save and not path.exists():
                        c.install(path, lambda stream: stream.write(preview))
                    if path.read_bytes() != preview:
                        raise ValueError("Review card changed")
                    keys[k] = address
                    total["logical"] += 1
            choices.append((row, i, cell, record, keys))
        assert len(seen) == run["packets"] == len(archive.namelist())
        assert set(archive.namelist()) == {k + ".eqg" for k in seen}
    assert (
        total["questions"] == 128
        and total["logical"] == 96
        and total["written"] == run["issued"]
    )
    assert set(p.stem for p in s.CARDS.glob("*.png")) == set(cards)
    return choices, dict(
        distinct=len(cards), cards=c.digest("".join(sorted(cards))), totals=total
    )


def main(pin):
    started = s.begin("mask")
    run = s.read("write", pin)
    _, verified = check(run, True)
    s.publish(
        "mask",
        started,
        run["bindings"]
        | s.bind(s.path("write"), s.R / "mask.py", prior.prior.R / "mask.py"),
        write=pin,
        **verified,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
