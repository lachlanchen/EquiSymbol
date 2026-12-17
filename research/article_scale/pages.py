"""An independent, content-based admission pass before collecting model replies."""

from collections import Counter
import os
import sys
from time import perf_counter

import numpy as np

from research import screen_stream_shaped as old
from research.overlap_reading import inputs as printed
from research.reading_transfer.overlap import Runs
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write

from . import sources as r

PUBLIC = r.PUBLIC / "pages.json"
PRIVATE = r.HOME / "scan.json"
PRINTS = r.HOME / "print.json"
VIEWS = printed.VIEWS


def previous(articles):
    """Complete 47-character check supplementing the historical 64-run screen."""
    normalized = [r.norm(x["passage"]) for x in articles]
    found = set()
    listed = {}
    original = r.old.first.old
    for name, documents in original.previous():
        current = [r.norm(p["context"]) for p in original.passages(documents)]
        count = set()
        for first in range(0, len(current), 20000):
            index = Runs(current[first : first + 20000])
            count.update(i for i, text in enumerate(normalized) if index.hit(text))
        listed[name] = len(count)
        found |= count
    return found, listed


def select(articles, report):
    rows = []
    c = Counter()
    for i, (doc, flag) in enumerate(zip(articles, report["flags"], strict=True)):
        c["examined"] += 1
        if i in report["early"]:
            c["historical"] += 1
        elif len(old.panel.retained(doc["passage"])) < old.WIDTH:
            c["short"] += 1
        elif flag:
            c["pretrained"] += 1
        elif len(rows) >= 256:
            c["surplus"] += 1
        else:
            rows.append(doc)
            c["kept"] += 1
    assert len(articles) == sum(n for k, n in c.items() if k != "examined")
    return rows, c


def bind(pin):
    r.check(pin)
    assert old.WIDTH == 47 and sha(old.pages.SOURCE) == old.ARCHIVE
    return dict(
        sources=pin,
        training=old.ARCHIVE,
        mask=sha(old.pages.DROPPED),
        model=printed.MODEL,
        transfer=r.PRIOR,
        code={
            str(k): sha(k)
            for k in (
                *old.BOUND,
                "research/reserve_stream_shaped.py",
                "research/article_scale/pages.py",
                "research/reading_transfer/overlap.py",
                "research/overlap_reading/inputs.py",
                "research/reading_confirmation/requests.py",
                "research/reserve_external_drawing.py",
            )
        },
    )


def checked(pin):
    if not pin or sha(PUBLIC) != pin:
        raise ValueError("Require the article scale screen digest")
    m = read(PUBLIC)
    assert m["bindings"] == bind(m["bindings"]["sources"])
    assert sha(PRIVATE) == m["witnesses"] and sha(PRINTS) == m["pictures"]
    return m


def requests(pin, *, pixels=True):
    doc = checked(pin)
    record = read(PRIVATE)
    articles = read(r.QUESTIONS)
    proven = {int(k) for row in record["witnesses"].values() for k in row if int(k) < len(articles)}
    assert [i in proven for i in range(len(articles))] == record["flags"]
    entries, c = select(articles, record)
    assert doc["counts"] == c and [s["id"] for s in entries] == doc["addresses"]
    tables = read(PRINTS)
    pages = None
    if pixels:
        again, pages = printed.draw(entries)
        assert tables == again
    return entries, tables, pages


def main(pin):
    root = cpu()
    t = perf_counter()
    if any(z.exists() for z in (PUBLIC, PRIVATE, PRINTS)):
        raise FileExistsError("Use the original admission")
    b = bind(pin)
    x = read(r.QUESTIONS)
    early, summary = previous(x)
    print("earlier", len(early), len(x), flush=True)
    info = old.pages.authenticated(old.ARCHIVE)
    assert b["mask"] == info["bindings"][str(old.pages.DROPPED)]
    omitted = read(old.pages.DROPPED)
    codec, _ = old.pages.lexicon()
    pools = old.pages.reader(codec, "fit")
    text = [s["passage"] for s in x]
    n = len(text)
    text += old.probes(codec, pools, omitted)
    search = old.Screen(text)
    groups = {}
    witness = {}
    hit = np.zeros(n, dtype=bool)
    for j, name in enumerate(old.pages.GROUPS):
        start = perf_counter()
        stat, hits = search.run(pools, j, omitted[name])
        ref = info["fit"]["groups"][name]
        assert hits[n + j, 0] > 0 and all(stat[key] == ref[key] for key in ("records", "glyphs"))
        address = search.confirm(codec, pools.inputs[j], hits, text)
        assert len(address) == int((hits[:, 0] > 0).sum())
        witness[name] = address
        matched = hits[:n, 0] > 0
        hit |= matched
        groups[name] = dict(
            **stat,
            elapsed=perf_counter() - start,
            positive_probe=True,
            matched=int(matched.sum()),
            verified=len(address),
        )
        print(name, int(matched.sum()), round(groups[name]["elapsed"], 1), flush=True)
    totals = {k: sum(m[k] for m in groups.values()) for k in old.FIELDS}
    assert totals["records"] == 9258002 and totals["glyphs"] == 14692328578
    write(PRIVATE, dict(flags=hit.tolist(), witnesses=witness, early=sorted(early)))

    kept, counts = select(x, read(PRIVATE))
    photos, pages = printed.draw(kept)
    write(PRINTS, photos)
    cost = receipt(root, t)
    assert cost["seconds"] < 5400 and cost["swap_bytes"] == 0
    write(
        PUBLIC,
        dict(
            bindings=b,
            groups=groups,
            totals=totals,
            earlier=summary,
            counts=counts,
            addresses=[z["id"] for z in kept],
            minimum=128,
            documents_sufficient=len(kept) >= 128,
            binary=search.code,
            training_table=old.sha256_bytes(pools.table),
            mapping=old.sha256_bytes(search.keep),
            witnesses=sha(PRIVATE),
            pictures=sha(PRINTS),
            images=len(pages),
            image_bytes=sum(map(len, pages.values())),
            cost=cost,
        ),
    )
    assert requests(sha(PUBLIC), pixels=False)[:2] == (kept, photos)
    print("terminal", counts, sha(PUBLIC), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
