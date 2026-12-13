"""New field questions and a named regression on the previously studied set."""

from __future__ import annotations

from collections import Counter, defaultdict
from time import perf_counter
import sys
from radial.stream_codec import StreamCodec
from radial.stream_shelf import normalized
from research.stream_legend import sha, read, write
from research import stream_excerpt_panel as study
from research import stream_entry_pairs as old
from research.stream_history_pairs import h
from research.emit_stream_inline import cpu, receipt

PLAN = study.OUT / "learning.md"
REG = "ee1704033109af9edacbc2778757303f6c9b543a811a464da86ab7a7a77686be"
PANEL = "615bfd850289c7fdb339bcb114da927dd20fa179f5d4621963d5964981669026"
PAIRS = "8790841b42b1f7d3fcd359aa558e2f458b5e18be557c1d8f897af1e180cab56d"
REPORT = study.OUT / "controls.json"
ASK = study.HERE / "fields.json"
KEY = study.HERE / "fields-reference.json"
SPLITS = ("dev", "test")
PROMPTS = (
    (
        "Look in {s} for the word {w}. What do you see next to {f}? Reply with just the exact value.",
        "I need one item for “{w}”. From the {s} section, transcribe the {f} field alone. No other words.",
        "Open the entry for {w} and extract only “{f}” from {s}. Preserve all the spelling and punctuation.",
        "For my notes on {w}, copy the {f} in {s}. Leave out everything except the value itself.",
    ),
    (
        "帮我从{s}查一下「{w}」。{f}这一项写了什么？请只抄原文。",
        "想核对一下{w}，把{s}的{f}内容原封不动地发来，别带别的字。",
        "打开{w}这条记录，我只需要{s}给的“{f}”，请一字不改。",
        "请帮我摘出“{w}”在{s}里的{f}，回答里只留这一项的原始内容。",
    ),
)


def bindings():
    if not __debug__ or sha(study.REPORT) != PANEL or sha(PLAN) != REG or sha(old.PUBLIC_DATA) != PAIRS:
        raise ValueError("Unbound selection")
    assert read(old.PUBLIC_DATA)["pins"] == old.checks()
    return {
        str(p): sha(p)
        for p in (
            study.REPORT,
            PLAN,
            old.PUBLIC_DATA,
            study.edition.CODEC,
            old.PUBLIC / "dev.json",
            old.PUBLIC / "test.json",
            "research/stream_entry_pairs.py",
            "research/stream_shelf.py",
            "research/stream_excerpt_controls.py",
        )
    }


def choose(codec):
    groups = defaultdict(list)
    for head, page in old.scan(old.SHELF / "dev.db"):
        assert normalized(page.head) == head
        if not page.head.isprintable() or not page.head or len(page.head) > 96:
            continue
        raw = page.text()
        if old.HAZARD.search(raw) or old.LOOP.search(raw) or "\x00" in raw or "\ufffd" in raw:
            continue
        for label in old.patterns(page.head):
            fields = old.pair(page, label, codec)
            if fields is None:
                continue
            rank = h("excerpts/848102/" + label + "/" + head)
            groups[label].append((rank, head, page.group))
    used = set()
    with old.reader("dev", pictures=False) as shelf:
        for label in old.CHOICES:
            count = 0
            for rank, head, g in sorted(groups[label]):
                if g in used:
                    continue
                page = shelf.lookup(head)
                fields = old.pair(page, label, codec)
                assert page.group == g and fields
                for j, d in enumerate(fields):
                    z = (count + j) % 2
                    q = PROMPTS[z][(count // 2 + j) % 4].format(
                        s=old.LABELS[d["source"]], f=d["field"], w=page.head
                    )
                    assert len(codec.encode(q)) + len(codec.encode(page.text())) + 112 + 20 <= 1024
                    d.update(language=("en", "zh")[z], question=q)
                yield dict(
                    group=label,
                    head=page.head,
                    family=g,
                    rank=rank,
                    page_sha=h(page.text()),
                    questions=fields,
                )
                count += 1
                used.add(g)
                if count >= 16:
                    break


def enroll():
    voc = StreamCodec.load(study.edition.CODEC)
    # The older paired study is complete. This is reuse, not fresh evaluation.
    used = old.enrolled(PAIRS)
    articles = dict(dev=list(choose(voc)), test=used["test"])
    rosters = []
    queries = []
    keys = []
    groups = set()
    tallies = defaultdict(Counter)
    for part, items in articles.items():
        with old.reader(part, pictures=False) as db:
            for p in items:
                assert p["family"] not in groups
                groups.add(p["family"])
                tallies[part][p["group"]] += 1
                page = db.lookup(p["head"])
                assert page.group == p["family"] and p["page_sha"] == h(page.text())
                first, second = old.pair(page, p["group"], voc)
                labels = []
                hashes = []
                for ref, q in zip((first, second), p["questions"], strict=True):
                    assert ref.items() <= q.items()
                    label = dict(
                        index=len(queries),
                        article=len(keys),
                        language=q["language"],
                        part=part,
                        sha=h(q["question"]),
                    )
                    queries.append(dict(**label, question=q["question"]))
                    hashes.append(label)
                    labels.append(q["reference"])
                assert normalized(labels[0]) != normalized(labels[1])
                common = dict(
                    index=len(keys), part=part, group=p["group"], record=p["page_sha"], rank=p["rank"]
                )
                keys.append(dict(**common, family=p["family"], head=p["head"], values=labels))
                rosters.append(dict(**common, questions=hashes))
    assert len({q["sha"] for q in queries}) == len(queries) == 2 * len(keys)
    assert not groups.intersection({p["family"] for p in used["fit"]})
    return queries, keys, dict(n=len(keys), counts={k: dict(tallies[k]) for k in SPLITS}, roster=rosters)


def inputs(pin):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Missing controls")
    report = read(REPORT)
    assert report["bindings"] == bindings() and sha(ASK) == report["sources"]
    q = read(ASK)
    assert len(q) == 2 * report["n"]
    for a, x in zip(q, (s for r in report["roster"] for s in r["questions"]), strict=True):
        assert dict(**x, question=a["question"]) == a and h(a["question"]) == a["sha"]
    return report, q


def main(reg):
    start = perf_counter()
    cg = cpu()
    assert reg == REG and not any(f.exists() for f in (REPORT, ASK, KEY))
    b = bindings()
    q, k, r = enroll()
    assert bindings() == b
    write(ASK, q)
    write(KEY, k)
    write(REPORT, dict(**r, bindings=b, sources=sha(ASK), references=sha(KEY), cost=receipt(cg, start)))
    print("sealed", sha(REPORT), r["counts"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
