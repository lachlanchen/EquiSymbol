"""Reconstruct all input planes and compute rectangular overlaps on FIT only."""

from collections import Counter
import sys
import torch
from equisymbol.visual_dialogue import page_alphabet as pa, inline, volume, prompt, ink
from research.inline_glyphs import prepare as fit, choose, learn, traces
from research.visual_dialogue import prepare, common as c
from research.reading_field import study as d
from . import study as s


def order(turns):
    seq = learn.order(turns)
    assert len(seq) == 768 and all(sum(map(len, b)) == 16 for b in seq)
    return seq, c.digest(c.orjson.dumps(seq))


def project():
    from transformers import AutoProcessor

    start = s.begin("data")
    bound = s.bind(s.R / "project.py", "research/visual_library/choose.py")
    c.check(choose.E / "result.json", s.OLD)
    src = choose.source(s.REQUESTS, "fit")
    assert len(src) == 3072
    root, rev = d.folder("8b")
    proc = AutoProcessor.from_pretrained(root, local_files_only=True)
    prepare.address(proc)
    inline.ports().check(proc)
    geo = []
    sizes = Counter()
    with volume.library() as book, fit.Data(s.PLANES) as store:
        seq, digest = order(store.turns)
        for i, row in enumerate(src):
            t = traces.supplied(book, row)
            img, boxes = t.render()
            page = prompt.Plane.prepare(proc, img, prompt.PAGE)
            sizes[len(t.rows)] += 1
            geo.append(dict(index=i, rank=row["rank"], size=img.size, boxes=boxes))
            assert len(row["questions"]) == 4
            for j, q in enumerate(row["questions"]):
                r = store.turns[4 * i + j]
                assert (
                    r["rank"] == row["rank"]
                    and r["count"] == len(boxes)
                    and (r["index"], r["j"]) == (i, j)
                )
                im = fit.old.student_photo(q)
                assert ink.visual_hash(im) == q["question"]
                question = prompt.Plane.prepare(proc, im, prompt.ASK)
                live = inline.query(proc, question, page)
                stored = store.prompt(r)
                assert live.ids == stored.ids and not set(live.ids).intersection(
                    inline.ports().unused
                )
                for a, b in zip(live.planes, stored.planes, strict=True):
                    assert a.grid == b.grid and torch.equal(a.values, b.values)
                if not j:
                    pa.weights(img.size, boxes, page.grid)
            if (i + 1) % 256 == 0:
                print("verified", i + 1, flush=True)
        assert len(store.turns) == 12288
        stats = fit.summary(store.turns)
        extra = sum(
            len(g)
            * max(len(store.turns[k]["ids"]) + len(store.turns[k]["y"]) - 1 for k in g)
            for step in seq
            for g in step
        )
    manifest = c.rows(s.W / "geometry.jsonl.gz", geo)
    s.publish(
        "data",
        start,
        bound,
        order=digest,
        stats=stats,
        geometry=manifest,
        requests=s.REQUESTS,
        planes=s.PLANES,
        revision=rev,
        padded=extra,
        inventory=sizes,
        measured_pages=len(src),
    )


if __name__ == "__main__":
    assert len(sys.argv) == 1
    project()
