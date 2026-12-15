"""Prepare independent printed views and verify all old image addresses, without labels."""

from collections import defaultdict, Counter
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from radial.stream_folio import Folio
from research import emit_stream_parallel as old, enroll_stream_links as prints
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows

roster = prints.roster
PUBLIC = old.data.PUBLIC / "paired-ink"
PRIVATE = old.data.PRIVATE / "paired-ink"
PLAN = "4054fa65cf24be799633576e328c201291b30df1d07c684e5e5f0bbd4fb71f5a"
PRIOR = "f1f4381e48105d412c245148f3f753ad706c811a417b47e003671ea79469678c"
MORE = "6cfc961e9cd93fd9572f39b190b27cb3f771d8472d335a861e5cf7a0aeb89591"
META = PUBLIC / "sources.json"
ROWS = PRIVATE / "requests.gz"
BANK = PRIVATE / "pictures.zip"
TOTAL = 2 * 498 + 3 * 705 + 2 * 606


def sources():
    assert __debug__ and sha(PUBLIC / "plan.md") == PLAN
    assert sha(prints.SCHEDULE) == old.link.training.SOURCE
    check = read(prints.SCHEDULE)
    assert check["bindings"] == prints.bindings()
    doc = old.data.closed(old.train.plan.MATERIAL)
    assert sha(old.FREEZE) == PRIOR
    return dict(
        plan=PLAN,
        prior=PRIOR,
        material=old.train.plan.MATERIAL,
        printing=sha(prints.SCHEDULE),
        roster=prints.RESERVED,
        faces=check["bindings"]["faces"],
        masks=doc["files"]["development.gz"],
        script=sha(Path(__file__)),
    )


def original():
    # The source-only ledger is separate from its accepted response ledger.
    _, candidates = roster.prior.census.screened(roster.SCREENED)
    original_by_rank = {x["rank"]: x for x in candidates}
    assert len(candidates) == len(original_by_rank)
    press = prints.Press()
    shape = prints.Shaper()
    partial = prints.variants()
    counter = Counter()
    seen = defaultdict(set)
    for row, q, p in roster.read_source(prints.RESERVED, future=True):
        item = original_by_rank[row["rank"]]
        assert item["group"] == row["group"] and item["language"] == row["language"]
        assert "answers" not in item
        s, b = shape(item["question"]), shape(item["context"])
        assert s.cells == q and b.cells == p
        for view in prints.views(row["language"]):
            ink = p
            if view != "same":
                ink, _, _ = press.replace(
                    p, prints.labels(b), partial if view == "forms" else {}, counter, seen
                )
            assert len(ink) == len(p)
            yield (
                dict(
                    corpus="mlqa",
                    language=row["language"],
                    article=row["group"],
                    panel=row["panel"],
                    uid=row["index"],
                    view=view,
                ),
                q,
                ink,
            )
    doc = old.data.closed(old.train.plan.MATERIAL)
    bank = old.data.restore(doc, "development")
    for record in old.data.rows(doc, "development"):
        for view in ("original", "alternate"):
            q, p = old.data.view(record, bank, view)
            yield (
                dict(
                    corpus="drcd",
                    language="zh",
                    article=record["article"],
                    panel="development",
                    uid=record["uid"],
                    view=view,
                ),
                q,
                p,
            )


def verified_anchors():
    expected = {}
    for meta, q, p, _ in prints.inputs(old.link.training.SOURCE):
        key = meta["index"], meta["view"]
        assert key not in expected
        expected[key] = (meta["group"], q.fingerprint, p.fingerprint)
    assert len(expected) == 776
    return expected


def generate(book, count):
    locked = verified_anchors()
    seen = set()
    for i, (m, q, p) in enumerate(original()):
        unique = m["corpus"], m["uid"], m["view"]
        assert unique not in seen and len(p) + len(q) <= 960
        seen.add(unique)
        assert q == q.strip_labels() and p == p.strip_labels()
        if m["panel"] == "reserve":
            assert locked.pop((m["uid"], m["view"])) == (m["article"], q.fingerprint, p.fingerprint)
        count["/".join(m[k] for k in ("panel", "language", "view"))] += 1
        yield dict(
            **m, ordinal=i, q=q.fingerprint, p=p.fingerprint, question=book.add(q), passage=book.add(p)
        )
    assert not locked and len(seen) == TOTAL


def reopen(pin):
    if not __debug__ or not pin or sha(META) != pin:
        raise ValueError("Require the external image seal")
    doc = read(META)
    assert doc["source"] == sources() and sha(BANK) == doc["bank"]
    with ZipFile(BANK) as f:
        letters = roster.restore(f)
    assert len(letters) == doc["letters"]
    for i, r in enumerate(load_rows(ROWS, doc["rows"])):
        q, p = (Folio(tuple(letters[x] for x in r.pop(name))) for name in ("question", "passage"))
        assert i == r["ordinal"] and (r["q"], r["p"]) == (q.fingerprint, p.fingerprint)
        yield r, q, p
    assert i + 1 == TOTAL


def main():
    cg = cpu()
    start = perf_counter()
    assert len(sys.argv) == 2 and sys.argv[1] == PLAN
    inputs = sources()
    if any(x.exists() for x in (META, BANK, ROWS)):
        raise FileExistsError("Keep first corpus")
    book = roster.Palette()
    cnt = Counter()
    key = save_rows(ROWS, generate(book, cnt))
    book.export(BANK)
    assert sum(cnt.values()) == TOTAL
    write(
        META,
        dict(
            source=inputs,
            rows=key,
            letters=len(book.cells),
            bank=sha(BANK),
            count=cnt,
            anchors=776,
            total=TOTAL,
            cost=receipt(cg, start),
        ),
    )
    first = sha(META)
    for (r, q, p), (m, z, y) in zip(reopen(first), original(), strict=True):
        assert q == z and p == y and all(m[k] == r[k] for k in m)
    print(first, cnt)


if __name__ == "__main__":
    main()
