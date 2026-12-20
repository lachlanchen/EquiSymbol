"""Exclude previous MLQA articles across languages before considering new pairs."""

from zipfile import ZipFile
import sys

from research.follow_ink import sources as s
from .study import c, W, R, EXTRA, previous, start, publish


def family(doc):
    return c.digest(previous.norm(doc["title"])), frozenset(
        c.digest(q["id"]) for p in doc["paragraphs"] for q in p["qas"]
    )


def admit(archive, old, history):
    used = {p["title"] for p in old["exams"]}
    banned = s.Registry(history)
    # Extend rather than mutate the earlier panel. When a single translation
    # matches an earlier assessment, suppress all its questions here.
    all_sets = {code: s.mlqa(archive, code) for code in previous.LANGS}
    linked = {}
    for articles in all_sets.values():
        for doc in articles:
            title, ids = family(doc)
            linked.setdefault(title, set()).update(ids)
    for articles in all_sets.values():
        for doc in articles:
            name, ids = family(doc)
            if ids & banned.ids or any(
                c.digest(previous.norm(p["context"])) in banned.pages
                or any(
                    c.digest(previous.norm(q["question"])) in banned.questions
                    for q in p["qas"]
                )
                for p in doc["paragraphs"]
            ):
                used.add(name)
    seen = {i for title in used for i in linked.get(title, ())}
    seen.update(c.digest(v) for p in old["exams"] for v in p["ids"])
    seen.update(banned.ids)
    old_pages = {p["page"] for p in old["exams"]}
    for articles in all_sets.values():
        for doc in articles:
            for p in doc["paragraphs"]:
                if c.digest(p["context"]) in old_pages:
                    banned.remember(
                        dict(
                            page=p["context"],
                            questions=[
                                dict(id=q["id"], ask=q["question"]) for q in p["qas"]
                            ],
                        )
                    )
    report = {}
    samples = {}
    codec = s.partner_bytes()
    for lang in EXTRA:
        candidates = []
        for d in all_sets[lang]:
            title, ids = family(d)
            if title in used or seen & linked[title]:
                continue
            candidates.append(d)
        # Source selection is final before inference. Research releases can
        # split a single title across several articles. Reject repeated links.
        chosen, stats = s.select(
            candidates, lang, False, codec, s.Registry(vars(banned)), 10**7
        )
        cap = 128 if lang == "en" else 64
        kept = []
        for page in chosen:
            if len(kept) >= cap:
                break
            title = page["title"]
            if title in used or seen & linked[title]:
                continue
            used.add(title)
            seen.update(linked[title])
            kept.append(page)
            banned.remember(page)
        report[lang] = dict(
            articles=len(all_sets[lang]),
            allowed=len(candidates),
            eligible=stats,
            kept=len(kept),
        )
        samples[lang] = kept
    return s.partition(samples), report


def run(pin):
    tick = start("sources")
    original = previous.receipt("sources", pin)
    history = previous.receipt("history", original["history"])
    with ZipFile(s.files()[-1]) as zipfile:
        (panel, gold), counts = admit(zipfile, original, history)
    all_prior = original["exams"] + list(
        c.consume(previous.E / "training-index.jsonl.gz", original["training_index"])
    )
    pages = {x["page"] for x in all_prior}
    questions = {k for x in all_prior for k in x["requests"]}
    before = len(pages), len(questions)
    for item in panel:
        meta = s.describe(item)
        pages.add(meta["page"])
        questions.update(meta["requests"])
    if len(pages) != before[0] + len(panel) or len(questions) != before[1] + 2 * len(
        panel
    ):
        raise ValueError("Not disjoint from original material")
    W.mkdir(exist_ok=True, parents=True)
    ledgers = {
        k: c.rows(W / (k + ".jsonl.gz"), rows)
        for k, rows in (("panel", panel), ("references", gold))
    }
    print({code: r["kept"] for code, r in counts.items()})
    publish(
        "sources",
        dict(
            earlier=pin,
            counts=counts,
            confirm=counts["en"]["kept"] >= 64,
            private=ledgers,
            cases=[s.describe(x) for x in panel],
            zip=original["originals"]["MLQA_V1.zip"],
        ),
        tick,
        [R / "reserve.py", previous.R / "sources.py", previous.R / "paper.py"],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
