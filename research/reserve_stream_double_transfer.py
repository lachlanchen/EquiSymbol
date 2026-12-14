"""Separate source-only diagnostic with one original question per paragraph."""

from collections import Counter
from time import perf_counter
import sys

from research import reserve_stream_written_transfer as first
from research.reserve_stream_written_transfer import PUBLIC, PRIVATE, base, questions
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

POLICY = PUBLIC / "two-paragraphs.md"
RULE = "912f0dec87a31f0b95432a6f7c1ccb681b840f44372c299749beb37e473a687a"
PREVIOUS = "a808816358cff75f24ec9bb5e8e3707cd43a84f375718e63cd322d497471eb45"
SALT = "visible-feedback/parallel/v1"
CODE = "research/reserve_stream_double_transfer.py"
SIGNED = PUBLIC / "single-questions.json"
SOURCES = PRIVATE / "single-questions.json"
KEY = PRIVATE / "single.references.json"


def bindings(pin):
    if not __debug__ or pin != RULE or sha(POLICY) != RULE or sha(first.SIGNED) != PREVIOUS:
        raise ValueError("Missing protocol or original candidates")
    return dict(prior=PREVIOUS, protocol=RULE, code=sha(CODE), salt=SALT)


def admit(p, lang, codec, oldtext, oldq, ids):
    text = p["context"]
    if base.norm(text) in oldtext or len(base.retained(text)) < first.screen.WIDTH:
        return
    for q in p["qas"]:
        ask = q["question"]
        norm = base.norm(ask)
        if not norm or norm in oldq or q["id"] in ids or len(text) + len(ask) > 2000:
            continue
        answers = questions.forms(q, text, True)
        if not answers or not all(map(base.norm, answers)):
            continue
        label = answers[0]
        start = text.index(label)
        if text.find(label, start + 1) >= 0 or base.norm(label) in norm:
            continue
        if len(codec.encode(questions.reading(text, ask, lang))) <= 960:
            return dict(context=text, question=ask, id=q["id"]), dict(
                offset=[start, start + len(label)], answers=list(answers)
            )


def choose(previous):
    raw, family, roots, oldtext, oldq, _ = base.denominators()
    reserved = read(base.OPTIONS)
    blocked = {q["group"] for q in reserved + previous}
    used = set()
    for q in reserved:
        oldtext.add(base.norm(q["context"]))
        oldq.update(base.norm(x["query"]) for x in q["queries"])
        used.update(x["id"] for x in q["queries"])
    for q in previous:
        oldtext.add(base.norm(q["context"]))
        oldq.update(map(base.norm, q["questions"]))
        used.update(q["ids"])
    codec = questions.native_codec()
    candidates = []
    references = {}
    summary = {}
    for lang in first.LANGUAGES:
        picked = {}
        counter = Counter()
        for d, doc in enumerate(raw[lang]):
            title = base.norm(doc["title"])
            root = family.root(title)
            group = base.signature(root)
            if not title or group in blocked or root in roots:
                counter["old"] += 1
                continue
            counter["documents"] += 1
            for j, p in enumerate(doc["paragraphs"]):
                counter["paragraphs"] += 1
                value = admit(p, lang, codec, oldtext, oldq, used)
                if not value:
                    continue
                counter["admitted"] += 1
                rank = base.signature([SALT, lang, root, [d, j]])
                if group not in picked or rank < picked[group][0]["rank"]:
                    query, key = value
                    picked[group] = (
                        dict(language=lang, group=group, rank=rank, address=[d, j], **query),
                        key,
                    )
        ordered = sorted(picked.values(), key=lambda v: v[0]["rank"])[:1024]
        summary[lang] = dict(events=dict(counter), groups=len(picked), selected=len(ordered))
        print(lang, summary[lang], flush=True)
        for source, key in ordered:
            candidates.append(source)
            references[source["rank"]] = key
    assert len(candidates) == len(references)
    return candidates, references, summary


def admission(pin):
    if not __debug__ or sha(SIGNED) != pin:
        raise ValueError("Expected double-passage nomination hash")
    result = read(SIGNED)
    if result["bindings"] != bindings(RULE) or result["sources"] != sha(SOURCES):
        raise ValueError("Unexpected follow-up source")
    return first.admission(PREVIOUS), read(SOURCES)


def main(pin):
    start = perf_counter()
    root = cpu()
    bind = bindings(pin)
    previous = first.admission(PREVIOUS)
    if any(p.exists() for p in (KEY, SIGNED, SOURCES)):
        raise FileExistsError(SIGNED)
    candidates, references, summary = choose(previous)
    write(KEY, references)
    write(SOURCES, candidates)
    result = dict(
        bindings=bind,
        counts=summary,
        sources=sha(SOURCES),
        references=sha(KEY),
        cost=receipt(root, start),
    )
    assert not result["cost"]["swap_bytes"] and result["cost"]["seconds"] < 5400
    write(SIGNED, result)
    print("Additional candidates", sha(SIGNED), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
