"""Use only source-side parquet columns. One entry per published row."""

from collections import Counter
from zipfile import ZipFile, ZipInfo
from research.visual_reading import reserve as printing
from . import study as s
from .study import c


def rotate(records):
    n = len(records)
    for i, row in enumerate(records):
        row["donor"] = next(
            y["i"]
            for d in range(1, n)
            if (y := records[(i + d) % n])["title"] != row["title"]
            and y["page"] != row["page"]
        )


def main():
    t, b = s.begin(
        "sources",
        s.ROOT / "sources.py",
        "research/answer_transfer/printer.py",
        "research/visual_reading/reserve.py",
    )
    raw = {k: s.raw_rows(k) for k in s.DOMAINS}
    font = printing.Print("en")
    b.update(c.pins([font.path] + [s.fetch(k) for k in s.DOMAINS]))
    rows = []
    seen = set()

    def paint(text):
        if not font.supports(text):
            return None
        im, positions = font.print(text)
        assert len(positions) == len(text)
        ink = printing.encode(im, "clean")
        h = c.digest(ink)
        if h not in seen:
            seen.add(h)
            zipfile.writestr(ZipInfo(h), ink)
        return h

    info = {}
    with ZipFile(s.WORK / s.PICS, "x", allowZip64=True) as zipfile:
        for k, rr in raw.items():
            local = []
            for ordinal, r in enumerate(rr):
                page = s.address(r["context"])
                query = s.address(r["question"])
                pk, qk = paint(page), paint(query)
                assert r["id"] and isinstance(r["title"], str)
                z = dict(
                    i=len(rows),
                    domain=k,
                    ordinal=ordinal,
                    id=c.digest(r["id"]),
                    title=c.digest(r["title"]),
                    context=c.digest(r["context"]),
                    question=c.digest(r["question"]),
                    page=page,
                    page_png=pk,
                    query=query,
                    query_png=qk,
                )
                rows.append(z)
                local.append(z)
            rotate(local)
            assert len(set(z["id"] for z in local)) == len(local)
            info[k] = dict(
                count=len(local),
                titles=len(set(z["title"] for z in local)),
                pages=len(set(z["page"] for z in local)),
                questions=len(set(z["query"] for z in local)),
                page_missing=sum(not z["page_png"] for z in local),
                question_missing=sum(not z["query_png"] for z in local),
                long_page=sum(len(z["page"]) > 4096 for z in local),
                long_question=sum(len(z["query"]) > 256 for z in local),
            )
            print(k, info[k], flush=True)
    counts = Counter()
    with ZipFile(s.WORK / s.PICS) as z:
        assert set(z.namelist()) == seen and len(z.namelist()) == len(seen)
        for value in seen:
            s.blob(z, value)
        for req in s.requests(rows):
            counts[req["view"]] += 1
    assert list(counts.values()) == [s.TOTAL] * 3
    files = {s.SOURCE: c.rows(s.WORK / s.SOURCE, rows), s.PICS: c.sha(s.WORK / s.PICS)}
    s.finish(
        "sources",
        t,
        b,
        files=files,
        source_columns=s.FIELDS,
        summary=info,
        entries=counts,
    )


if __name__ == "__main__":
    main()
