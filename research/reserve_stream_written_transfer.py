"""Hold out paired reading questions before fitting the conditional writer."""

from __future__ import annotations

from collections import Counter
from time import perf_counter
import sys

from research import reserve_stream_shaped as base, screen_stream_shaped as screen
from research import stream_reply_roster as questions, stream_visual_dialogue as corpus
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

PUBLIC = corpus.PUBLIC / "transfer"
PRIVATE = corpus.HERE / "transfer"
PLAN = PUBLIC / "protocol.md"
PIN = "4c6df635fd3a5cc1e07cdaae5beb7f90237051996230d801aaf8752d8943763e"
SALT = "visible-feedback/reading/v1"
SIGNED = PUBLIC / "candidates.json"
SOURCES = PRIVATE / "candidates.json"
ANSWERS = PRIVATE / "questions.answers.json"
LANGUAGES = ("zh", "en")
BUILD = (
    "research/reserve_stream_written_transfer.py",
    "research/stream_exam_kit.py",
    "research/stream_visual_dialogue.py",
    "research/stream_episodes.py",
)


def bindings(pin):
    if not __debug__ or pin != PIN or sha(PLAN) != pin:
        raise ValueError("Authenticate the enrollment rules")
    return dict(
        protocol=PIN,
        prior=screen.authorize(screen.SIGNED),
        graph=base.bind(base.RULE),
        salt=SALT,
        scripts={k: sha(k) for k in BUILD},
    )


def intervals(text, pair):
    offsets = []
    for q in pair:
        key = q["answers"][0]
        pos = text.find(key)
        if pos < 0 or not key or text.find(key, pos + 1) >= 0 or not base.norm(key):
            return
        if any(base.norm(key) in base.norm(x["question"]) for x in pair):
            return
        offsets.append([pos, pos + len(key)])
    (a, b), (c, d) = offsets
    if b <= c or d <= a:
        return offsets


def choose():
    raw, family, roots, oldtext, oldq, stats = base.denominators()
    reserved = read(base.OPTIONS)
    blocked = {q["group"] for q in reserved}
    assert len(reserved) == 445
    for q in reserved:
        oldtext.add(base.norm(q["context"]))
        oldq.update(base.norm(x["query"]) for x in q["queries"])
    codec = questions.native_codec()
    inputs = []
    solutions = {}
    counts = {}
    for lang in LANGUAGES:
        seen = Counter()
        groups = {}
        for d, doc in enumerate(raw[lang]):
            title = base.norm(doc["title"])
            root = family.root(title)
            group = base.signature(root)
            if not title or root in roots:
                seen["earlier"] += 1
                continue
            if group in blocked:
                seen["other_languages"] += 1
                continue
            seen["documents"] += 1
            for j, paragraph in enumerate(doc["paragraphs"]):
                seen["paragraphs"] += 1
                if len(base.retained(paragraph["context"])) < screen.WIDTH:
                    seen["short"] += 1
                    continue
                value = questions.pair(paragraph, lang, codec, (oldtext, oldq))
                if value is None:
                    seen["no_pair"] += 1
                    continue
                text, pair = value
                if max(len(q["question"]) for q in pair) + len(text) + 6 > 4096:
                    seen["too_long"] += 1
                    continue
                locations = intervals(text, pair)
                if not locations:
                    seen["leak_repeat_or_overlap"] += 1
                    continue
                rank = base.signature([SALT, lang, root, [d, j]])
                seen["eligible"] += 1
                if group in groups and groups[group][0]["rank"] < rank:
                    continue
                source = dict(
                    language=lang,
                    group=group,
                    rank=rank,
                    address=[d, j],
                    context=text,
                    questions=[q["question"] for q in pair],
                    ids=[q["id"] for q in pair],
                )
                key = dict(offsets=locations, answers=[list(q["answers"]) for q in pair])
                groups[group] = source, key
        counts[lang] = dict(documents=len(raw[lang]), events=dict(seen), candidates=len(groups))
        print(lang, counts[lang], flush=True)
        for source, key in sorted(groups.values(), key=lambda z: z[0]["rank"]):
            inputs.append(source)
            solutions[source["rank"]] = key
    assert len(inputs) == len(solutions)
    return inputs, solutions, dict(earlier=stats, other_groups=len(blocked), observed=counts)


def admission(pin):
    if not __debug__ or sha(SIGNED) != pin:
        raise ValueError("Candidate seal required")
    item = read(SIGNED)
    if sha(SOURCES) != item["sources"] or item["bindings"] != bindings(PIN):
        raise ValueError("Candidate source changed")
    return read(SOURCES)


def main(pin):
    start = perf_counter()
    root = cpu()
    bind = bindings(pin)
    if any(p.exists() for p in (SIGNED, SOURCES, ANSWERS)):
        raise FileExistsError(SIGNED)
    inputs, answers, summary = choose()
    write(SOURCES, inputs)
    write(ANSWERS, answers)
    result = dict(
        bindings=bind,
        **summary,
        sources=sha(SOURCES),
        references=sha(ANSWERS),
        cost=receipt(root, start),
    )
    assert not result["cost"]["swap_bytes"] and result["cost"]["seconds"] < 5400
    write(SIGNED, result)
    print("First nominations", sha(SIGNED), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
