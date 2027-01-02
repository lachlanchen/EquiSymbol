"""Pre-answer panel, exact rows, disjoint phases and questions stored privately."""

from collections import Counter
from unicodedata import normalize
import sys
from . import study as s
from .study import c

PROMPT = {
    "en": {
        "address": "Where is {} located? Give the full address.",
        "local": "What is the telephone number at {} itself?",
        "office": "Which number handles office enquiries for {}?",
    },
    "tc": {
        "address": "{}設在哪裏？請列出完整地址。",
        "local": "要直接致電{}，應撥甚麼號碼？",
        "office": "查詢{}的事宜，辦公時間應致電哪個號碼？",
    },
}


def paragraph(text):
    return " ".join(text.split())


def slim(text):
    return "".join(normalize("NFKC", text).casefold().split())


def tsv(page):
    return "\n".join(
        "\t".join(paragraph(r[k]["text"]) for k in s.CELLS)
        for r in [page["header"], *page["rows"]]
    )


def foil(pages, i):
    recipient = pages[i]
    seen = slim(tsv(recipient))
    for off in range(1, len(pages)):
        trial = pages[(i + off) % len(pages)]
        if (trial["part"], trial["lang"]) != (recipient["part"], recipient["lang"]):
            continue
        name = paragraph(trial["rows"][0]["name"]["text"])
        if slim(name) not in seen:
            return trial["index"], name
    raise ValueError("No unrelated district")


def entries(pages):
    for i, page in enumerate(pages):
        row = tsv(page)
        assert 0 < len(row) <= 4096
        base = dict(
            index=page["index"],
            district=page["district"],
            lang=page["lang"],
            part=page["part"],
            picture=page["sha"],
            table=c.digest(row.encode()),
            typed_size=len(row),
        )
        items = []
        for number, item in enumerate(page["rows"]):
            name = paragraph(item["name"]["text"])
            assert name and item["row"] == number + 1
            items.extend(
                (number, name, q, None) for q in ("address", "local", "office")
            )
        other, absent = foil(pages, i)
        items.append((None, absent, "address", other))
        for number, name, k, donor in items:
            query = PROMPT[page["lang"]][k].format(name)
            yield dict(
                **base,
                row=number,
                role=k,
                request=query,
                question=c.digest(query.encode()),
                donor=donor,
                id=f"{page['index']}-"
                + (str(number) + "-" + k if number is not None else "absent"),
            )


def main(pin):
    t, b, parent = s.begin("panel", [s.R / "panel.py"], "capture", pin)
    files = {}
    counts = Counter()
    public = []
    sizes = {}
    for part in s.PARTS:
        fn = part + ".json"
        pages = c.read(s.W / fn, parent["files"][fn])
        assert len({q["index"] for q in pages}) == len(pages)
        assert all(
            q["part"] == part and q["sha"] == parent["cases"][q["index"]]["sha"]
            for q in pages
        )
        items = list(entries(pages))
        assert len({q["id"] for q in items}) == len(items)
        assert len(items) == len(pages) + 3 * sum(len(z["rows"]) for z in pages)
        assert len({(q["index"], q["question"]) for q in items}) == len(items)
        fn = part + "-jobs.jsonl.gz"
        files[fn] = c.rows(s.W / fn, items)
        sizes[part] = len(items)
        for q in items:
            public.append({k: v for k, v in q.items() if k != "request"})
            counts[
                "_".join(
                    [part, q["lang"], q["role"] if q["row"] is not None else "absent"]
                )
            ] += 1
    print(counts, flush=True)
    s.finish(
        "panel",
        t,
        b,
        files,
        capture=pin,
        source=parent["source"],
        counts=counts,
        sizes=sizes,
        cases=public,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
