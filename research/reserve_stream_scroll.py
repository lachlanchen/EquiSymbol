"""Preserve paragraph and full-article visual questions under a single holdout."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile
import sys
from time import perf_counter
from tempfile import TemporaryDirectory

from radial.stream_folio import Folio
from research import reserve_stream_votes as short
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows

PUBLIC = Path("evidence/stream-v1/page-encoder/scroll")
HERE = Path(".local/stream-v1/page-encoder/scroll")
PLAN = "1ac61153ca9306fc2a049a69df09a766cdc811ed7ac3df4d61be560474dbe99b"
EARLIER = "2a64ac8cde08c0a880e54623104762a2c8ea5631a74d3bcd9cab074002b4bffb"
PRIVATE = HERE / "inputs"
RESULT = PUBLIC / "inputs.json"
LANGS = ("en", "zh")
CODE = [
    "research/reserve_stream_scroll.py",
    "research/reserve_stream_votes.py",
    "research/enroll_stream_votes.py",
    "research/reserve_stream_glance.py",
    "research/reserve_stream_shaped.py",
    "research/stream_exam_kit.py",
    "research/enroll_stream_parallel.py",
    "radial/stream_shaping.py",
    "radial/stream_folio.py",
]
N = 1190
FILES = ("pixels.zip", "pages.gz", "questions.gz", "references.gz")
MAX_GLOBAL = 16368
MAX_ARTICLE = 64**3


def bind():
    if not __debug__ or sha(PUBLIC / "design.md") != PLAN:
        raise ValueError("Changed scroll study")
    old = short.signed(EARLIER)
    return dict(
        plan=PLAN, prior=EARLIER, xquad=short.XQUAD, counts=old["paired"], code={p: sha(p) for p in CODE}
    )


def digest(cells):
    import hashlib

    h = hashlib.sha256(b"folio/1")
    for g in cells:
        h.update(bytes.fromhex(g.digest))
    return h.hexdigest()


def flatten(book, paragraphs, space):
    starts = []
    article = []
    rows = []
    for p in paragraphs:
        if rows:
            article.extend(space.cells)
        starts.append(len(article))
        article.extend(p.cells.cells)
        rows.append(dict(ids=book.add(p.cells), digest=p.fingerprint))
    assert len(article) <= MAX_ARTICLE
    item = dict(
        length=len(article),
        digest=digest(article),
        paragraphs=rows,
        blank=book.add(space),
        starts=starts,
    )
    return item


def full_sites(visible, answers):
    """Include spans above the one-answer width only for a source reachability check."""
    valid = {}
    for item in answers:
        term = item["text"]
        if not term:
            continue
        i = visible.text.find(term)
        while i >= 0:
            pair = visible.locate(i, i + len(term))
            if pair:
                seq = visible.cells.take(range(*pair))
                assert visible.recover(pair[0], seq) == term
                if any(g.rgba != b"\xff" * (4 * g.width * g.height) for g in seq.cells):
                    valid[pair] = seq.fingerprint
            i = visible.text.find(term, i + 1)
    return [[a, b, v] for (a, b), v in sorted(valid.items())]


def gather(folder, lang):
    src = short.src
    painter = src.Shaper()
    space = painter(" ").cells
    assert len(space) == 1
    book = src.paper.Palette()
    guard, _ = src.twin.protected()
    docs = short.raw(lang)
    priors = read(short.ENROLL)["parts"][lang]
    match = {r["ordinal"]: r for r, _, _ in short.reopen(lang, priors)}
    selection = []
    table = []
    references = []
    items = []
    links = []
    for d, doc in enumerate(docs):
        parts = doc["paragraphs"]
        if any(guard.overlaps(p["context"]) for p in parts) or guard.overlaps(
            " ".join(p["context"] for p in parts)
        ):
            raise ValueError("A source overlaps the reservation")
        shapes = [painter(p["context"]) for p in parts]
        article = flatten(book, shapes, space)
        article["doc"] = d
        table.append(article)
        for i, (row, shaped) in enumerate(zip(parts, shapes, strict=True)):
            for j, qa in enumerate(row["qas"]):
                k = len(items)
                assert not guard.overlaps(qa["question"])
                q = painter(qa["question"])
                sites, ok, bad = src.sites(shaped, qa["answers"])
                full = full_sites(shaped, qa["answers"])
                assert sites == [a for a in full if a[1] - a[0] <= 96]
                n, m = len(q.cells), len(shaped.cells)
                assert 0 < n <= 576 and m > 0
                old = match.get(k)
                assert (old is not None) == (n + m <= 960 and bool(sites))
                if old is not None:
                    assert old["source"] == [d, i, j]
                    assert (q.fingerprint, shaped.fingerprint) == (old["q_pixels"], old["p_pixels"])
                    selection.append(k)
                # Neither the topic, paragraph number nor publisher question ID reaches the reader.
                items.append(
                    dict(doc=d, paragraph=i, index=k, question=book.add(q.cells), q=q.fingerprint)
                )
                links.append((d, i, j, qa["id"]))
                references.append(
                    dict(
                        index=k,
                        doc=d,
                        paragraph=i,
                        offsets=shaped.offsets,
                        base=article["starts"][i],
                        sizes=[n, m, article["length"]],
                        sites=sites,
                        all_widths=full,
                        verified=ok,
                        absent=bad,
                        previous=None if old is None else old["index"],
                    )
                )
    assert len(items) == len(links) == N and len({r[-1] for r in links}) == N
    assert len(selection) == len(match)
    assert len(table) == 48 and sum(len(page["paragraphs"]) for page in table) == 240
    folder.mkdir()
    book.export(folder / "pixels.zip")
    for key, rows in [("pages", table), ("questions", items), ("references", references)]:
        save_rows(folder / (key + ".gz"), rows)
    counts = dict(
        questions=N,
        pages=len(table),
        previous=len(selection),
        glyph_types=len(book.cells),
        checked_starts=sum(r["verified"] for r in references),
        unverified_starts=sum(r["absent"] for r in references),
        one_span=sum(bool(r["sites"]) for r in references),
        multiple=sum(bool(r["all_widths"]) for r in references),
        longest_question=max(r["sizes"][0] for r in references),
    )
    for i, role in enumerate(("paragraph", "article"), start=1):
        count = [r["sizes"][i] for r in references]
        extended = [r for r in references if r["sizes"][0] + r["sizes"][i] > 960]
        beyond = 0
        for r in extended:
            start = r["base"] if i == 2 else 0
            beyond += bool(r["sites"]) and all(
                end + start + r["sizes"][0] > 960 for _, end, _ in r["sites"]
            )
        counts[role] = dict(
            minimum=min(count),
            maximum=max(count),
            total=sum(count),
            over=len(extended),
            over_documents=len({r["doc"] for r in extended}),
            beyond_prefix=beyond,
            global_available=sum(k <= MAX_GLOBAL for k in count),
        )
    return dict(files={k: sha(folder / k) for k in FILES}, counts=counts), links


def enrolled(pin):
    if not pin or sha(RESULT) != pin:
        raise ValueError("Supply both-language release")
    doc = read(RESULT)
    assert doc["bindings"] == bind() and tuple(doc["sides"]) == LANGS
    for name, v in doc["sides"].items():
        assert v["files"] == {k: sha(PRIVATE / name / k) for k in FILES}
    return doc


def reopen(folder, info):
    def restore(ids):
        assert ids and all(
            isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(bank) for i in ids
        )
        return Folio(tuple(bank[i] for i in ids))

    with ZipFile(folder / "pixels.zip") as z:
        assert sha(folder / "pixels.zip") == info["files"]["pixels.zip"]
        bank = short.src.paper.restore(z)
    assert len(bank) == info["counts"]["glyph_types"] and all(g == g.anonymous() for g in bank)
    paragraphs = []
    articles = []
    for k, row in enumerate(load_rows(folder / "pages.gz", info["files"]["pages.gz"])):
        assert k == row["doc"]
        group = []
        whole = []
        blank = restore(row["blank"])
        assert len(blank) == 1
        for start, ref in zip(row["starts"], row["paragraphs"], strict=True):
            page = restore(ref["ids"])
            assert page.fingerprint == ref["digest"]
            if group:
                whole.extend(blank.cells)
            assert start == len(whole)
            group.append(page)
            whole.extend(page.cells)
        assert len(whole) == row["length"] and digest(whole) == row["digest"]
        articles.append(tuple(whole))
        paragraphs.append(group)
    assert len(articles) == 48
    used = 0
    for q in load_rows(folder / "questions.gz", info["files"]["questions.gz"]):
        query = restore(q["question"])
        assert q["index"] == used and query.fingerprint == q["q"]
        yield used, query, paragraphs[q["doc"]][q["paragraph"]], articles[q["doc"]]
        used += 1
    assert used == N


def main(pin):
    cg = cpu()
    start = perf_counter()
    if RESULT.exists() or PRIVATE.exists() or pin != PLAN:
        raise ValueError("Unsigned or reused inputs")
    bindings = bind()
    HERE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=HERE) as tmp:
        sides = {}
        order = []
        for lang in LANGS:
            folder = Path(tmp) / lang
            report, ids = gather(folder, lang)
            sides[lang] = report
            order.append(ids)
            assert sum(1 for _ in reopen(folder, report)) == N
        assert order[0] == order[1] and bindings == bind()
        Path(tmp).rename(PRIVATE)
    write(RESULT, dict(bindings=bindings, sides=sides, matched=N, cost=receipt(cg, start)))
    print(sha(RESULT), read(RESULT)["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
