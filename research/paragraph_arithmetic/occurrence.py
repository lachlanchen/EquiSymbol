"""Keep both original DROP questions with a repeated ID. FIT is unchanged."""

from collections import Counter
from hashlib import sha256
import numpy as np
from . import course
from .course import grammar, net, build, c, visible, LABEL, load_base, state, cells


def annotated():
    pages = course.corpus("dev")
    seen = {}
    collisions = []
    for k, page in pages.items():
        for i, row in enumerate(page["qa_pairs"]):
            key = row["query_id"]
            if key in seen:
                p, j = seen[key]
                assert (
                    p == k
                    and j < i
                    and page["qa_pairs"][j]["question"] != row["question"]
                )
                collisions.append((p, j, i))
                # evaluate_json maps by query_id. Only this dictionary key changes.
                row["query_id"] = key + "#occurrence-" + str(i)
            else:
                seen[key] = (k, i)
    assert len(collisions) == 1 and len(seen) == 9535
    assert len({r["query_id"] for v in pages.values() for r in v["qa_pairs"]}) == 9536
    return pages


def rows():
    # At dev discard all annotations here, including the primary. They
    # are used only by the downstream scorer after the joint freeze.
    records = []
    outgoing = []
    sources = Counter()
    text_hash = sha256()
    page_hash = sha256()
    for key, doc in annotated().items():
        line = visible(doc["passage"])
        paragraph = line[: net.PAGE]
        assert paragraph
        parsed = list(grammar.scan(grammar.spelling(paragraph)))
        places = parsed[: grammar.MAXIMUM]
        sources["paragraph"] += 1
        sources["shortened_page"] += int(paragraph != line)
        sources["excess_places"] += int(len(parsed) > grammar.MAXIMUM)
        page_hash.update((key + "\0" + paragraph + "\0").encode())
        for index, row in enumerate(doc["qa_pairs"]):
            request = visible(row["question"])
            question = request[: net.QUESTION]
            assert question
            sources["questions"] += 1
            sources["shortened_question"] += int(request != question)
            text_hash.update(
                (key + "\0" + row["query_id"] + "\0" + question + "\0").encode()
            )
            sites = []
            label = LABEL
            records.append(
                dict(
                    id=row["query_id"],
                    key=key,
                    index=index,
                    passage=paragraph,
                    question=question,
                    language="en",
                    collection="DROP",
                    sites=sites,
                    absent=not sites,
                )
            )
            outgoing.append((places, label))
    assert len(set(x["id"] for x in records)) == len(records)
    return (
        records,
        outgoing,
        dict(
            original={},
            retained={},
            inventory=dict(sources),
            routes={},
            source=text_hash.hexdigest(),
            paragraphs=page_hash.hexdigest(),
            original_ids=9535,
            disambiguated=1,
        ),
    )


def prepare(folder):
    items, outgoing, counts = rows()
    print("sources", "dev", counts, flush=True)
    chars = set(grammar.KNOWN)
    for item in items:
        chars.update(item["question"])
        chars.update(item["passage"])
    models = load_base()
    ids, inv, lex, keys = build.table(chars, folder)
    # We use the old compiler only when its actual segmentation vocabulary
    # and camera table are the same as in the serving manifest.
    files, _ = build.dependency()
    assert c.sha(files["phrases"]) == c.sha(state(models, "phrases"))
    assert c.sha(build.cache.PATH) == c.sha(state(models, "table"))
    number_inventory = cells(items, outgoing, ids, keys, folder)
    lookup = build.geometry()
    np.save(folder / "geometry.npy", lookup, allow_pickle=False)
    compiled = build.encode(items, folder / "fields", ids, lex, keys, lookup)
    ledger = c.rows(
        folder / "inputs.gz",
        (
            {k: t[k] for k in ["key", "index", "id", "question", "passage"]}
            for t in items
        ),
    )
    return dict(
        coverage=counts,
        inventory=inv,
        compiled=compiled,
        numbers=number_inventory,
        source_rows=ledger,
    )
