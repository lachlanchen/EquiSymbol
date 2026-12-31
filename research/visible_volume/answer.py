"""Keep page choice separate from the ordinary Daily picture writer."""

from collections import Counter
from time import perf_counter_ns as clock
import sys
from equisymbol import visible_book as v, immediate as wire
from equisymbol.day import desk
from equisymbol.document_eye import library
from radial.stream_folio import png
from research.reading_switch import emit as metric
from . import study as s
from .study import c, d


def inputs():
    return [
        s.R / "answer.py",
        s.R / "rank.py",
        s.file("rank"),
        d.path("rank"),
        "equisymbol/document_eye/library.py",
        "equisymbol/day/desk.py",
        "equisymbol/ink_choice.py",
        "equisymbol/page_auto.py",
        "equisymbol/immediate.py",
        "research/reading_field/fetch.py",
        *metric.assets(),
    ]


def method_orders(pin):
    cases, fresh = s.ranks(pin)
    old = d.read("rank", s.ORDER)
    historical = {r["row"]: r for r in d.rows(old, "order.gz")}
    for case, group in zip(cases, fresh, strict=True):
        count = case["count"]
        for question, answer in zip(case["questions"], group["queries"], strict=True):
            i = question["row"]
            r = historical[i]
            assert r["group"] == case["group"] and r["query"] == question["ink"]
            orders = {}
            for key in ("match", "bm25"):
                hits = answer["ranks"][key]
                assert sorted(hits, key=lambda h: (-h["score"], h["page"])) == hits
                row = [h["page"] for h in hits]
                assert len(set(row)) == len(row) and all(0 < j <= count for j in row)
                orders[key] = row
            for key in ("full", "typed"):
                orders[key] = r["results"][key]["order"]
                assert sorted(orders[key]) == list(range(1, count + 1))
            if orders["match"]:
                orders["displaced"] = [
                    1 + (orders["match"][0] - 1 + count // 2) % count
                ]
            else:
                orders["displaced"] = []
            yield case, question, orders


def prompt(page, question):
    return {
        "page": {"kind": "pixels", "data": wire.encode(page)},
        "mode": "ask",
        "question": {"kind": "text", "data": v.INSTRUCTION + question},
    }


def render(data, numbers):
    with library.pdf(data) as doc:
        return {p: png(library.render(doc, p - 1)) for p in sorted(set(numbers))}


def main(pin):
    import torch

    t, b = s.start("answers", *inputs(), small=False)
    requests = list(method_orders(pin))
    assert len(requests) == 112 and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    begin = metric.energy()
    launched = clock()
    app = desk.Desk.load("8b")
    loaded = clock()
    counts = Counter()
    rows = []
    times = Counter()
    current = None
    for case, q, orders in requests:
        if current != case["group"]:
            data = d.document(case).read_bytes()
            current = case["group"]
            print("document", current, "calls", counts["calls"], flush=True)
        pages = {k: w[0] if w else None for k, w in orders.items()}
        tic = clock()
        images = render(data, [p for p in pages.values() if p is not None])
        keys = {p: c.digest(img) for p, img in images.items()}
        times["pictures"] += clock() - tic
        replies = {}
        for k in s.METHODS:
            n = pages[k]
            if n is None:
                counts["missing"] += 1
                continue
            counts["pages"] += 1
            if keys[n] in replies:
                counts["shared"] += 1
                continue
            tic = clock()
            result = app.answer(prompt(images[n], q["text"]))
            times["answers"] += clock() - tic
            counts["calls"] += 1
            replies[keys[n]] = result
        rows.append(
            dict(
                group=current,
                row=q["row"],
                query=q["ink"],
                pages=pages,
                pixels={str(k): key for k, key in keys.items()},
                replies=replies,
            )
        )
    torch.cuda.synchronize()
    finish = metric.energy()
    assert counts["calls"] + counts["shared"] == counts["pages"]
    assert counts["missing"] + counts["pages"] == 560
    assert torch.cuda.max_memory_allocated() < 22.6 * (1 << 30)
    s.end(
        "answers",
        t,
        b,
        rank=pin,
        replies=c.rows(s.RESPONSES, rows),
        model=app.about(),
        counts=counts,
        request_ns=times,
        restore_ns=loaded - launched,
        before=begin,
        after=finish,
        joules=metric.money(begin, finish),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        board=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
