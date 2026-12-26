"""Reconstruct every glyph boundary. Retain no hidden key in the search channel."""

from collections import Counter
from zipfile import ZipFile
import sys

from research.visual_dialogue import common as c, prepare, responses
from equisymbol.visual_dialogue import glyph_concordance as g
from . import study as s, copy_pages as copy


def replay(note):
    assert note["baseline"] == s.PANEL and note["instruction"] == g.COPY
    with prepare.Planes("panel", s.old.REPLAY) as cache:
        jobs = list(copy.manifest(cache))
    assert c.digest(c.orjson.dumps(jobs)) == note["visual"]
    counts = {k: Counter() for k in ("page", "question")}
    for stamp, (start, groups) in zip(note["blocks"], copy.chunks(jobs), strict=True):
        root = s.NOTES / str(start)
        assert stamp["start"] == start and c.read(root / "block.json") == stamp
        rows = c.consume(root / "items.jsonl.gz", stamp["items"])
        seen = set()
        with ZipFile(c.check(root / "glyphs.zip", stamp["glyphs"])) as z:
            for item, job in zip(
                rows, (r for group in groups for r in group), strict=True
            ):
                assert all(item[k] == v for k, v in job.items())
                answer = responses.replay(z, item, seen)
                assert 1 <= len(answer.decisions) <= job["limit"] and (
                    answer.stop != "cap" or len(answer.decisions) == job["limit"]
                )
                identities = g.shapes(answer.displayed.ink.strip_labels())
                counts[job["kind"]].update(
                    calls=1,
                    decisions=len(answer.decisions),
                    cells=len(identities),
                    **{answer.stop: 1},
                )
                yield dict(
                    pair=job["pair"],
                    slot=job["slot"],
                    source=job["source"],
                    packet=item["packet"],
                    library=job["library"],
                    keys=[b.hex() for b in identities],
                )
            assert len(seen) == stamp["distinct"] == len(z.infolist())
            assert {k + ".eqg" for k in seen} == set(z.namelist())
        if (start + 32) % 160 == 0:
            print("replayed", start + 32, flush=True)
    assert counts == note["counts"]


def main(pin):
    t = s.begin("channels")
    note = s.read("notes", pin)
    rows = list(replay(note))
    assert {(r["pair"], r["slot"]) for r in rows} == {
        (i, j) for i in range(320) for j in (-1, 0, 1)
    }
    assert len(rows) == 960
    sig = c.rows(s.GLYPHS, rows)
    bound = note["bindings"] | s.bind(s.path("notes"), s.R / "notes_readback.py")
    s.publish(
        "channels",
        t,
        bound,
        notes=pin,
        keys=sig,
        counts=note["counts"],
        archives=len(note["blocks"]),
        replayed=len(rows),
        bytes=s.GLYPHS.stat().st_size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
