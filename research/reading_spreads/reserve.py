"""Fetch missing public papers once and keep answer-free requests separate."""

from ast import literal_eval
from collections import Counter, defaultdict
from pathlib import PurePath
from urllib.parse import quote
import sys

from equisymbol.document_eye import library, pages
from research.long_documents import reserve as single
from . import study as u
from .study import c, d

STAGE = "reservation"
# https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/discussions/4
# The HF object may have a different body. The original project copy
# has to match the same published byte count and SHA-256 as all copies.
BACKUP = "https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/main/data/documents/mi_phone.pdf"


def pick(raw):
    stats = Counter()
    entries = defaultdict(list)
    seen = set()
    for row, x in enumerate(raw):
        ns = sorted(set(literal_eval(x["evidence_pages"] or "[]")))
        if len(ns) != 2:
            stats["not_two"] += 1
            continue
        assert all(isinstance(i, int) and not isinstance(i, bool) for i in ns)
        # Reuse the original eligibility code on the unchanged question.
        status, pair = single.eligible(dict(x, evidence_pages=str(ns[:1])))
        if status != "ok":
            stats[status] += 1
            continue
        q, j = pair
        assert j == ns[0]
        book = x["doc_id"]
        assert PurePath(book).name == book
        if (book, q["text"]) in seen:
            stats["duplicate"] += 1
            continue
        seen.add((book, q["text"]))
        entries[book].append((dict(row=row, **q), ns))
        stats["admitted"] += 1
    return entries, stats


def main(pin):
    assert pin == u.SINGLE
    tick, bound = u.begin(
        STAGE,
        d.path("reservation"),
        d.R / "reserve.py",
        u.R / "reserve.py",
        d.A / "publisher.json",
        d.S / "library.py",
        d.S / "pages.py",
        pages.FONT,
        "equisymbol/visual_dialogue/print_run.py",
    )
    old = d.roster(d.read("reservation", pin))
    old_pages = {j["name"]: j for j in old}
    used = {x["row"] for j in old for x in j["questions"]}
    prior = {(j["name"], x["text"]) for j in old for x in j["questions"]}
    spec = c.read(d.A / "publisher.json", d.MANIFEST)
    raw = c.read(d.V2_FILE, d.V2)
    selected, stats = pick(raw)
    print(len(raw), len(selected), stats, flush=True)
    catalogue = []
    positions = []
    overlap = reused = 0
    count = Counter()
    for g, book in enumerate(sorted(selected, key=lambda k: c.digest("spread/" + k))):
        name = c.digest(book)
        path = d.P / (name + ".pdf")
        assert not path.is_symlink()
        url = BACKUP if book == "mi_phone.pdf" else single.PDF + quote(book, safe="")
        sha = single.get(url, path, spec[name])
        try:
            with library.pdf(path) as doc:
                n = len(doc)
        except ValueError:
            n = 0
        if name in old_pages:
            assert sha == old_pages[name]["sha"] and n == old_pages[name]["count"]
            overlap += 1
        prompts = []
        for q, ns in selected[book]:
            i = q["row"]
            assert i not in used
            reused += int((name, q["text"]) in prior)
            ok = 1 <= ns[0] < ns[1] <= n
            prompts.append(q)
            count.update(set(literal_eval(raw[i]["evidence_sources"])))
            positions.append(dict(group=g, row=i, pages=ns, valid=ok))
        catalogue.append(
            dict(
                group=g,
                name=name,
                sha=sha,
                bytes=path.stat().st_size,
                count=n,
                questions=prompts,
            )
        )
        print(g + 1, len(selected), n, flush=True)
    assert len(positions) == stats["admitted"] and len(raw) == sum(stats.values())
    files = {
        u.INPUTS: c.rows(u.W / u.INPUTS, catalogue),
        u.ADDRESSES: c.rows(u.W / u.ADDRESSES, positions),
    }
    assert u.rows(dict(files=files), u.INPUTS) == catalogue
    assert u.rows(dict(files=files), u.ADDRESSES) == positions
    u.publish(
        STAGE,
        tick,
        bound,
        single=pin,
        samples=d.V2,
        source=single.PDF,
        original_copy=BACKUP,
        selection=stats,
        questions=len(positions),
        documents=len(catalogue),
        sources=count,
        eligible_sheets=sum(r["count"] for r in catalogue),
        physical=sum(r["count"] >= 2 for r in catalogue),
        invalid=sum(not r["valid"] for r in positions),
        two_sheets=sum(r["count"] == 2 for r in catalogue),
        unique=len({r["sha"] for r in catalogue}),
        shared=overlap,
        repeated_question=reused,
        bytes=sum(x["bytes"] for x in catalogue),
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
