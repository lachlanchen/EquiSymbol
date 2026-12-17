"""Select new illustrated records behind the five earlier question cohorts."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from time import perf_counter

from radial.stream_edition import portfolio
from research import stream_written_cases as plan, stream_shelf, stream_dialogue_panel as panel
from research.pointer_width import enroll as prior
from research import enroll_ilm_refinement as pages
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read
from .source import CODE, HOME, OUT, verify

STUDY = "ef982aea1bcb029aed5633cde91b2abcb8afa2878623541dd62716c62c489266"
PREVIOUS = "c0b87eecf1beffdefb91f4e9721ee78e13b4e55d24b3ca44bed48b2c3ce7f91f"
TRAINING = "c887eced44e3586e6635bd38326774140cfdf3f384de5661dbee9b6cfa13858a"
BOOK = OUT / "sources.json"
PROMPTS = HOME / "originals.jsonl.gz"
KEY = HOME / "expected.jsonl.gz"
SPLITS = prior.SPLITS
SHEETS = prior.LAYOUTS


def bind():
    if not __debug__ or sha(OUT / "questions.md") != STUDY:
        raise ValueError("Use the prospective source study")
    return dict(
        study=STUDY,
        code=sha(CODE / "new_pages.py"),
        training=TRAINING,
        earlier=prior.authorize(PREVIOUS)["bindings"],
        previous=PREVIOUS,
        enrollment=sha(prior.__file__),
        generation=sha(pages.__file__),
    )


def checked(pin):
    if not pin or sha(BOOK) != pin:
        raise ValueError("Provide the article selection digest")
    doc = read(BOOK)
    if doc["bindings"] != bind() or sha(PROMPTS) != doc["prompts"]:
        raise ValueError("Changed sample or exposure set")
    return doc


def block():
    seen = prior.exposures()
    _, q, groups, heads, _, _, pictures, planes = seen
    prev = prior.authorize(PREVIOUS)
    for key, item in zip(load_rows(prior.LABELS, prev["labels"]), prev["cases"], strict=True):
        assert item["family"] == prior.h(key["family"]) and item["pictures"] == key["images"]
        groups.add(key["family"])
        heads.add(key["head"])
        pictures.update(key["images"])
        planes.update(key["planes"])
        q.update(x["question"] for x in item["questions"])
    return seen


def requests(pin):
    book = checked(pin)
    for p, r in zip(load_rows(PROMPTS, book["prompts"]), book["cases"], strict=True):
        assert (p["split"], p["ordinal"]) == (r["split"], r["ordinal"])
        assert len(p["questions"]) == 4 and set(p["pages"]) == set(SHEETS)
        yield p


def validate(cases, src, shelves, store):
    """Rebuild every pixel with the original book and the matching catalogue."""
    for item, key in cases:
        p = store.lookup(key["head"])
        assert p.head == key["head"] and p.group == key["family"] and prior.h(p.text()) == key["record"]
        shelf = shelves[key["split"]]
        doc = replace(p, pictures=tuple(key["items"]))
        tone, origin, _ = panel.edition.references(doc)
        assert key["pronunciation"] == tone.text and key["statement"] == origin.quote()
        drawings = panel.views(shelf, portfolio(doc))
        assert key["images"] == [g.digest for g in drawings]
        assert key["planes"] == list(map(panel.plane, drawings))
        assert item == pages.render(src, shelf, doc, key["order"], key["split"], key["ordinal"])
        for v in item["questions"]:
            prior.unpack(src.joint, v["wire"], v["source"])
        for v in item["pages"].values():
            prior.unpack(src.joint, v["wire"], v["page"])


def main():
    start = perf_counter()
    cg = cpu()
    if any(f.exists() for f in (BOOK, KEY, PROMPTS)):
        raise FileExistsError("Keep existing reservation")
    links = bind()
    verify(TRAINING)
    seen = block()
    used = (set(), set(), set())
    stats = {}
    cases = []
    src = plan.Sources()
    with ExitStack() as stack:
        store = stack.enter_context(stream_shelf.reader())
        shelves = {k: prior.Edition(k, store, stack) for k in SPLITS}
        for split, volume in shelves.items():
            current = Counter()
            cases.extend(prior.build(src, volume, seen, used, current))
            stats[split] = dict(current)
            print(split, stats[split], flush=True)
        validate(cases, src, shelves, store)
    groups, q, blocked, heads, ink, planes, images, prev = seen
    qs = [v["question"] for x, _ in cases for v in x["questions"]]
    assert not q.intersection(qs) and len(set(qs)) == 4 * len(cases) == len(qs)
    for name, deny, many in (
        ("family", blocked, False),
        ("head", heads, False),
        ("images", images, True),
        ("planes", prev, True),
    ):
        observed = [v for _, k in cases for v in (k[name] if many else [k[name]])]
        assert not deny.intersection(observed) and len(observed) == len(set(observed))
    for _, k in cases:
        assert (k["family"] in groups) == k["fit"]
        unseen = sum(k["images"][i] not in ink and k["planes"][i] not in planes for i in k["order"])
        assert unseen >= k["new"] > 0
    a = save_rows(PROMPTS, (x for x, k in cases))
    b = save_rows(KEY, (k for x, k in cases))
    assert list(zip(load_rows(PROMPTS, a), load_rows(KEY, b), strict=True)) == cases
    eligible = all(stats[p].get("retained", 0) >= 24 for p in SPLITS)
    cost = receipt(cg, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        BOOK,
        dict(
            bindings=links,
            counts=stats,
            prompts=a,
            labels=b,
            qualified=eligible,
            cases=[prior.project(x, k) for x, k in cases],
            cost=cost,
        ),
    )
    print(sha(BOOK), eligible, cost, flush=True)


if __name__ == "__main__":
    main()
