"""Round-trip every original source, comparing the two visual transports."""

import sys
from time import perf_counter
from zipfile import ZipFile
from equisymbol.visual_dialogue import ink
from research.glyph_page import pack
from research.positioned import source
from research.visual_dialogue import common as c
from . import study as s


def stats(rows):
    return dict(
        images=len(rows),
        **s.totals(rows),
        smaller=sum(r["wire"] < r["previous_wire"] for r in rows),
        larger=sum(r["wire"] > r["previous_wire"] for r in rows),
        no_marks=sum(not r["marks"] for r in rows),
        old_words=sum(r["words"] for r in rows),
        fragments=sum(r["fragments"] for r in rows),
        split_and_pack_s=sum(r["seconds"] for r in rows),
    )


def main(pin, first):
    t, b = s.begin(
        "pages",
        [
            s.E / "result.json",
            s.R / "pages.py",
            pack.s.path("pack"),
            pack.s.R / "pack.py",
            pack.s.R / "study.py",
            source.R / "source.py",
        ],
    )
    assert c.read(s.E / "result.json", first)["passed"]
    assert int(c.cost(t)["memory.max"]) <= 8 << 30
    manifest, roster, old = pack.release(pin)
    original = c.frames(manifest["panel"])
    roles = source.census(c.roster(manifest["panel"]))
    assert [r["rgb"] for r in roster] == list(roles)
    rows = []
    with ZipFile(old) as before, ZipFile(original) as frames:
        for r in roster:
            h = r["rgb"]
            sample = ink.photo(frames.read(h + ".png"))
            assert ink.visual_hash(sample) == h
            previous = pack.readpack(before, h)
            canonical = previous.render()
            assert (
                canonical.mode == sample.mode == "RGB" and canonical.size == sample.size
            )
            assert canonical.tobytes() == sample.tobytes()
            assert r["roles"] == roles[h] and previous.count == r["numbers"]["words"]
            assert len(previous.fragments) == r["numbers"]["fragments"]
            old_size = sum(
                before.getinfo(h + "/" + k).file_size for k in previous.pack()
            )
            assert old_size == r["numbers"]["bytes"]
            start = perf_counter()
            packet = s.w.split(sample).pack()
            elapsed = perf_counter() - start
            info = s.audit(packet, sample)
            result = s.w.tape.Stream.unpack(packet)
            view = result.render()
            assert (
                view.size == canonical.size
                and view.mode == "RGB"
                and view.tobytes() == canonical.tobytes()
            )
            assert info["pixels"] == r["numbers"]["pixels"]
            rows.append(
                dict(
                    source=h,
                    roles=r["roles"],
                    previous_wire=old_size,
                    previous_marks=len(previous.marks),
                    words=previous.count,
                    fragments=len(previous.fragments),
                    seconds=elapsed,
                    **info,
                )
            )
            if len(rows) % 128 == 0:
                print(len(rows), round(c.cost(t)["wall_s"], 2), flush=True)
    totals = stats(rows)
    src = manifest["counts"]["all"]
    assert (
        totals["images"] == len(set(x["source"] for x in rows)) == src["images"] == 1643
    )
    assert totals["previous_wire"]["total"] == src["bytes"]
    assert totals["previous_marks"]["total"] == src["words"] + src["fragments"]
    assert totals["pixels"]["total"] == src["pixels"]
    bands = {
        code: stats([r for r in rows if code in r["roles"]])
        for code in sorted(set().union(*roles.values()))
    }
    usage = {
        role: stats(
            [
                r
                for r in rows
                if any(suffix.endswith("/" + role) for suffix in r["roles"])
            ]
        )
        for role in ("request", "page")
    }
    ledger = c.rows(s.D / "transfer.jsonl.gz", rows)
    s.stamp(
        "pages",
        t,
        b,
        pack=pin,
        questions=first,
        totals=totals,
        role=usage,
        by_source=bands,
        verified=True,
        ledger=ledger,
        recovered_channels=3 * src["pixels"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
