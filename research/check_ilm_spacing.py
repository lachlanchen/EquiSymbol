"""Compare a local-period check with two independently frozen photo rosters."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile
import numpy as np
from PIL import Image
import fitz

from radial.ilm import spacing
from research import emit_book_point as pub
from research import check_ilm_paper as prior
from research.emit_book_point import check, read, sha, unpack, write, pack

HOME = prior.HOME / "spacing"
RESULT = HOME / "result.json"
ROWS = HOME / "rows.jsonl.gz"


def boxes(layout, view):
    return [q for group in layout.bands for q in group[view]]


def accuracy(centres, rects):
    groups = prior.hit_sets(centres, rects)
    singles = set().union(*(g for g in groups if len(g) == 1))
    multi = set().union(*(g for g in groups if len(g) > 1))
    return dict(
        centres=len(centres),
        cuts=len(groups),
        blank=sum(not g for g in groups),
        unique=len(singles),
        also_merged=len(singles & multi),
        merged_only=len(multi - singles),
        missing=len(centres) - len(singles | multi),
        multiple=sum(len(g) > 1 for g in groups),
    )


def photos():
    with ZipFile(prior.ARCHIVE) as z:
        for m, g, o in zip(
            unpack(prior.L / "sources.jsonl.gz"),
            unpack(prior.L / "targets.jsonl.gz"),
            unpack(prior.PRIVATE),
            strict=True,
        ):
            check(
                all(m[k] == o[k] for k in ("source", "book", "part", "key"))
                and m["pixels"] == g["pixels"]
                and [r["rect"] for r in g["rows"]] == m["lines"],
                "paper",
            )
            old = o["complete"]
            a = prior.page_rgba(m, z)
            check(sha256(a.tobytes()).hexdigest() == old["input"], "source pixels")
            before = perf_counter()
            res = spacing.analyze(Image.fromarray(a), both=True)
            dt = perf_counter() - before
            original = tuple(
                (tuple(map(tuple, r["phase"]["boxes"])), tuple(map(tuple, r["rate"]["boxes"])))
                for r in old["pred"]
            )
            check(
                res.prior.bands == original and res.prior.vertical == old["plan"]["v"],
                "original full-page camera",
            )
            centres = prior.references(g["rows"])
            changed = [
                any(left[k] != r[k] for left, r in zip(res.layout.bands, res.prior.bands))
                or len(res.layout.bands) != len(original)
                for k in (0, 1)
            ]

            def measure(v):
                refs = boxes(res.prior, v)
                stock = accuracy(centres, refs)
                return dict(
                    prior=stock,
                    adaptive=accuracy(centres, boxes(res.layout, v)) if changed[v] else stock,
                )

            yield dict(
                kind="book",
                split=m["book"] + "/" + m["part"],
                image=old["input"],
                spacing=res.spacing,
                changed=changed,
                vertical=res.layout.vertical,
                seconds=dt,
                phase=measure(0),
                rate=measure(1),
            )


def addresses():
    data = pub.plan.inputs(read(pub.plan.REG)["ledger"])
    with fitz.open(pub.AYTO) as doc:
        for label in pub.COHORT:
            pages = pub.roster(sha(pub.PREPARE), label)
            for page, f in zip(pages, [v for v in data["pages"] if v["part"] == label], strict=True):
                leaf = page["pdf_page"]
                check(f["page"] == leaf and page["source"] == f["source"], "address page")
                im = pub.render(doc[leaf - 1], page).convert("RGBA")
                begin = perf_counter()
                res = spacing.analyze(im, both=True)
                dt = perf_counter() - begin

                def same(layout):
                    lines = [i for i, row in enumerate(layout.bands) for _ in row[0]]
                    return np.array_equal(boxes(layout, 0), p["phase_boxes"]) and np.array_equal(
                        lines, p["phase_lines"]
                    )

                with np.load(pub.plan.data_path(f), allow_pickle=False) as p:
                    check(same(res.prior), "reference cuts")
                    changed = not same(res.layout)
                yield dict(
                    kind="address",
                    split="address/" + label,
                    image=f["source"],
                    spacing=res.spacing,
                    changed=[changed],
                    seconds=dt,
                    vertical=res.layout.vertical,
                    stock=len(boxes(res.prior, 0)),
                    adaptive=len(boxes(res.layout, 0)),
                )


def pool(rows):
    c = dict(
        count=len(rows),
        vertical=sum(v["vertical"] for v in rows),
        changed=sum(r["changed"][0] for r in rows),
        triggers=sum(r["spacing"]["trigger"] for r in rows),
        seconds=sum(r["seconds"] for r in rows),
    )
    if rows[0]["kind"] == "address":
        c.update(
            dict(
                previous=sum(r["stock"] for r in rows),
                adaptive=sum(r["adaptive"] for r in rows),
                pass_phase=c["changed"] == 0,
            )
        )
    else:
        for j, m in enumerate(("phase", "rate")):
            counts = {
                p: dict(sum((Counter(r[m][p]) for r in rows), Counter())) for p in ("prior", "adaptive")
            }
            for p in ("prior", "adaptive"):
                for name in rows[0][m][p]:
                    counts[p].setdefault(name, 0)
            c[m] = dict(changed=sum(r["changed"][j] for r in rows), **counts)
        a = c["phase"]["adaptive"]
        b = c["phase"]["prior"]
        c["pass_phase"] = a["unique"] >= b["unique"] and a["missing"] <= b["missing"]
    return c


def main(protocol, book, native):
    start = pub.begin()
    check(not RESULT.exists() and not ROWS.exists(), "existing assessment")
    check(sha(HOME / "protocol.md") == protocol and sha(prior.RESULT) == book, "design")
    header = read(prior.RESULT)
    check(
        header["binds"] == prior.binding(sha(prior.FROZEN), sha(prior.HOME / "protocol.md"))
        and sha(prior.PUBLIC) == header["ledger"],
        "book references",
    )
    pub.emitted(native)
    rows = []
    for iterator in (photos(), addresses()):
        for r in iterator:
            rows.append(r)
            if len(rows) % 20 == 0:
                print(len(rows), r["split"], round(perf_counter() - start, 2), flush=True)
    check(sum(r["kind"] == "book" for r in rows) == 287 and len(rows) == 352, "entire enrollment")
    groups = {k: pool([r for r in rows if r["split"] == k]) for k in sorted({r["split"] for r in rows})}
    pack(ROWS, rows)
    info = dict(
        protocol=protocol,
        book=book,
        native=native,
        groups=groups,
        rows=sha(ROWS),
        js=pub.digest(spacing.source().encode()),
        code={
            str(f): sha(f)
            for f in map(
                Path,
                ("radial/ilm/spacing.py", "radial/offline/spacing.js", "research/check_ilm_spacing.py"),
            )
        },
        preserved=all(v["pass_phase"] for v in groups.values()),
        cost=pub.cost(start),
    )
    write(RESULT, info)
    print(sha(RESULT), info["preserved"], info["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
