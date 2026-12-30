"""Compare the leading page images of one book before asking the writer.

The second pass uses the pictured question, even when the user typed it.
There are no answer strings, case identities or stored question features.
"""

from math import log
from time import perf_counter

from . import books, evidence, pages


def supported(app, collection):
    return bool(
        getattr(app, "writer", None) is not None
        and collection is not None
        and hasattr(getattr(collection, "books", None), "encoder")
        and callable(getattr(collection.books, "select", None))
    )


def ordered(entries):
    """Earlier search rank wins a tie after the log-rank allowance."""
    if not 1 <= len(entries) <= evidence.K:
        raise ValueError("Supply the best one to five pages")
    rows = []
    seen = set()
    for i, entry in enumerate(entries, 1):
        if entry["rank"] != i or entry["page"] in seen:
            raise ValueError("Each page needs a distinct search address")
        seen.add(entry["page"])
        result = entry["comparison"]
        margin = evidence.contrast(result["logits"])
        if margin != result["margin"] or result["page"] != entry["rgb"]:
            raise ArithmeticError("Evidence points to a different picture")
        rows.append(
            dict(
                entry, first_rank=i, search_score=entry["score"], score=margin - log(i)
            )
        )
    rows.sort(key=lambda v: -v["score"])
    if rows[0]["first_rank"] != 1 + evidence.best(
        [z["comparison"]["logits"] for z in entries]
    ):
        raise ArithmeticError("Page decision changed")
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def choose(net, collection, question, volume):
    if (
        not supported(net, collection)
        or not isinstance(volume, str)
        or volume not in collection.volumes
    ):
        raise ValueError(
            "Compare pages in one installed book with the visual writer and page encoder"
        )
    start = perf_counter()
    ranking, _ = collection.books.select(
        net.eye, question, book=volume, method="picture"
    )
    first = perf_counter()
    query = net.eye.question(question)
    if query.key != ranking.question or query.key != pages.identity(query.picture):
        raise ArithmeticError(
            "Question changed between the search and the page comparison"
        )
    document = collection.volumes[volume]
    rows = []
    for i in range(min(evidence.K, len(ranking.order))):
        candidate = ranking.entry(i)
        if candidate["book"] != volume:
            raise ArithmeticError("Page from a different volume")
        pic = books.load_pixel(document, candidate["page"])
        vote = evidence.vote(net, pic, query.picture)
        if (
            vote["question"] != ranking.question
            or pages.identity(pic) != candidate["rgb"]
        ):
            raise ArithmeticError("Changed pixels at the comparison step")
        rows.append(dict(candidate, comparison=vote))
    final = ordered(rows)
    number = final[0]["page"]
    view = document.page(number - 1)
    if view.key != final[0]["rgb"] or pages.identity(view.picture) != view.key:
        raise ArithmeticError("The chosen sheet changed before writing")
    elapsed = perf_counter() - start
    ties = sum(r["score"] == final[0]["score"] for r in final)
    details = dict(
        method="compare",
        results=final,
        pages=len(ranking.order),
        query=ranking.question,
        ties=ties,
        compared=len(final),
        search=first - start,
        elapsed=elapsed,
    )
    return view.picture, dict(
        book=volume,
        number=number,
        pdf=document.directory["source_sha256"],
        count=len(document.identities),
        rgb=view.key,
        rank=details,
    )
