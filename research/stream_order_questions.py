"""New requests about the same words. The identities, pixels and turns stay local."""

from __future__ import annotations
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from time import perf_counter
import unicodedata

import orjson

from radial.stream_edition import bind_page, bind_plain
from research import stream_excerpt_sources as docs
from research import stream_excerpt_data as base
from research import stream_excerpt_panel as panel
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_history_pairs import h
from research.stream_legend import sha, write, read

PUB = panel.OUT / "position"
PRIVATE = panel.HERE / "position"
FOLDER = PRIVATE / "cases"
QUESTIONS = PUB / "questions.json"
PLAN = PUB / "design.md"
SPEC = "a072d0ae384143d258236b7d57f0d5d9584ab583a36e59bbfb3634de6333ba11"
EARLIER = "a04a52c834f4407048d46de751974b901ad56ab443f0c6aafd80d475eafd6de4"
TRAIN = "7fe336f15d9eb225f1696c4c3ee1bcd69d6f30f7ee91496f55f59cbf76cf73e3"
PREVIOUS = "03cba223c7a5ccdc5ab9f56fb01fd87c6fcd0f5084552b96f74f293c0efea89a"
FIT = "4facc6f7e80de402cffd1eff48a12e5726eb371875e3761b8b00034d7d8cf38a"
N = 320
OLD = 2688
NEW = 1920
SEED = 848184

# Variant selection uses only the article ordinal and duplicate filters.
PAIRS = (
    (
        (
            "How do you say @? Show its forms through time and quote its $ with a source number.",
            "Please give the pinyin for @, pictures from every period in sequence and a numbered excerpt on its $.",
            "I need @ with its pronunciation, a timeline of actual forms, and the original English wording for its $. Cite the source.",
            "For @ can I get the sound, the older forms in chronological order and a short quotation for the $? Include the reference.",
            "Could I have @ with its reading, all the original forms by date and a citation for the $? Please quote the English.",
            "I'm studying @. Could you write its pinyin, show how it changed over time and quote the $ verbatim with a citation?",
            "Help me read @ in Mandarin. Show me each form from earliest to latest and reproduce the $ with the entry number.",
            "What is the pinyin of @? I'd like the sequence of drawings and a sourced English quote about its $.",
        ),
        (
            ("meaning", "shape origin"),
            ("definition", "origin of the character"),
            ("English sense", "early written form"),
            ("meaning in Unihan", "origin in Wiktionary"),
            ("definition from Unihan", "glyph origin from Wiktionary"),
            ("meaning in English", "pictorial history"),
            ("dictionary definition", "history of the written form"),
            ("meaning as defined by Unihan", "character origin as described on Wiktionary"),
        ),
    ),
    (
        (
            "@怎么读？按先后把各代字形列出来，再摘录$的英文原文，附出处编号。",
            "查下@的拼音和从前到现在的字形，再引一段$的英文，加上文献号。",
            "我在认@这个字，发音、字形演变图和$都想看。最后一项请直接引英文原句，编号也带上。",
            "@请标读音，贴上按时代排的原图。$这部分请照引英文并注明编号。",
            "能给我@的读法和历代原图吗？再配上$的英文原话和引文编号。",
            "想把@的读音和每个时代的字形放在一起，顺便摘一句$的英文，标清出处。",
            "请教一下@，要拼音、按时代排列的字形，还有$的英文原话，带上文献编号。",
            "麻烦把@的拼音和字形变化列个时间表，再从资料里摘出$的英文说明并标记来源。",
        ),
        (
            ("词义", "字形起源"),
            ("字义", "造字来历"),
            ("英文释义", "字源"),
            ("解释含义", "字形由来"),
            ("Unihan 里字义", "维基词典里字源"),
            ("这个字意思", "这个字造形来历"),
            ("字典定义", "形体来源"),
            ("Unihan 释义", "Wiktionary 字源"),
        ),
    ),
)
FREE = (
    (
        "Why is @ written that way?",
        "Tell me how the character @ came about.",
        "What's the story behind the shape of @?",
        "Where does the character @ come from?",
        "How did people originally write @?",
        "How did @ get its shape?",
        "Can you explain the origin of @ as a Chinese character?",
        "How has the written form of @ changed?",
        "What did @ look like in ancient China?",
        "Where did the shape of @ originate?",
    ),
    (
        "汉字@是怎么来的呀？",
        "@最早是怎样写的？",
        "@这个字为什么这么写？",
        "能讲一下@的字形演变吗？",
        "我想看看@字以前的模样。",
        "汉字@是怎么一步步变成现在的样子的？",
        "讲一讲@这个字的来历吧。",
        "@的写法是怎么演变过来的？",
        "古人怎么造出@这个字的？",
        "说说@的字源好不好？",
    ),
)


def clean(s):
    return "".join(unicodedata.normalize("NFKC", s).casefold().split())


def bindings():
    if not __debug__ or any(
        sha(k) != v
        for k, v in (
            (PLAN, SPEC),
            (docs.OUT, EARLIER),
            (base.FILE, TRAIN),
            (panel.OUT / "recount.json", PREVIOUS),
            (panel.OUT / "fit.json", FIT),
        )
    ):
        raise ValueError("Check prior releases")
    return {
        str(p): sha(p)
        for p in (
            PLAN,
            docs.OUT,
            base.FILE,
            panel.OUT / "recount.json",
            panel.OUT / "fit.json",
            "research/stream_order_questions.py",
            "research/stream_excerpt_sources.py",
            "radial/stream_edition.py",
            "research/stream_excerpt_data.py",
            "research/stream_exam_kit.py",
            "radial/stream_tape.py",
        )
    }


def prompts(head, j, z, forbidden):
    patterns, subjects = PAIRS[z]
    a, b = divmod(j, 8)

    def accept(texts):
        keys = set(map(clean, texts))
        if len(keys) != len(texts) or any(k in forbidden for k in keys):
            return False
        forbidden.update(keys)
        return True

    for t in range(64):
        k = (b + 3 * z + t // 8) % 8
        s = (a + z + 3 * b + t) % 8
        words = [patterns[k].replace("@", head).replace("$", q) for q in subjects[s]]
        if accept(words):
            break
    else:
        raise ValueError("No new matched question")
    for t in range(len(FREE[z])):
        short = FREE[z][(j + z + t) % len(FREE[z])].replace("@", head)
        if accept([short]):
            return (*words, short)
    raise ValueError("No unused natural question")


def make(folder):
    original, articles, pages, batches = docs.inputs(EARLIER)
    assert len(original) == OLD and sum(r["new"] for r in articles) == N
    joint = docs.language()[1]
    seen = {clean(docs.reopen(joint, docs.FOLDER, row["packet"]).project()) for row in original}
    original_count = len(seen)
    table = read(base.FILE)
    assert sha(base.FOLDER / "links.jsonl.gz") == table["assets"]["links.jsonl.gz"]
    with gzip.open(base.FOLDER / "links.jsonl.gz", "rb") as archive:
        nt = 0
        for row in archive:
            seen.add(clean(orjson.loads(row)[3]))
            nt += 1
        assert nt == table["requests"]
    before = len(seen)
    new = []
    prompts_new = []
    lookup = joint.alphabet.encode
    tags = set()
    limit = 0
    lines = {}
    addresses = docs.by_source("fit", {a["record"] for a in articles[:N]})
    with docs.reader("fit", pictures=True) as books:
        for j, a in enumerate(articles[:N]):
            page = books.lookup(addresses[a["record"]])
            assert h(page.text()) == a["record"]
            for z in range(2):
                for purpose, q in enumerate(prompts(page.head, j, z, seen)):
                    tag, surface = docs.store(
                        joint, folder, joint.alphabet.spelling.render(q.encode("utf8"))
                    )
                    assert surface.project() == q and tag not in tags and page.head in q
                    tags.add(tag)
                    row = dict(
                        packet=tag,
                        article=j,
                        lookup=bind_plain(lookup, q, title=True).prompt,
                        index=OLD + len(new),
                        set="alternate",
                    )
                    assert (
                        len(row["lookup"]) + 95 <= 1024 and row["index"] == OLD + 6 * j + 3 * z + purpose
                    )
                    new.append(row)
                    for view, index in (
                        ("given", a["given"]),
                        ("moved", a["moved"]),
                        ("donor", articles[(j + 1) % N]["given"]),
                    ):
                        if index not in lines:
                            p = pages[index]
                            ink = docs.reopen(joint, docs.FOLDER, p["sha"])
                            line, pictures = docs.inspect(ink)
                            assert [u.digest for u in pictures] == p["bank"]
                            lines[index] = line
                        args = bind_page(lookup, q, lines[index])
                        prompts_new.append(
                            dict(index=row["index"], view=view, article=index, prompt=args.prompt)
                        )
                        limit = max(limit, len(args.prompt))
    assert len(seen) - before == len(new) == NEW and len(prompts_new) == 3 * NEW
    write(folder / "new.json", new)
    save_rows(folder / "layouts.jsonl.gz", prompts_new)
    return dict(
        pages=N,
        questions=len(new),
        max_prompt=limit,
        over_full_budget=sum(len(r["prompt"]) + 255 > 1024 for r in prompts_new),
        over_limit=sum(len(r["prompt"]) > 1024 for r in prompts_new),
        ready=len(prompts_new),
        prior_lookups=len(original),
        prior_answers=len(batches),
        normalized_old=original_count,
        checked_training=nt,
        normalized_union_prior=before,
        addresses=h("".join(sorted(tags))),
        files={k: sha(folder / k) for k in ["new.json", "layouts.jsonl.gz"]},
    )


def cases(pin):
    if not pin or pin != sha(QUESTIONS):
        raise ValueError("Unbound transfer cases")
    report = read(QUESTIONS)
    if report["bindings"] != bindings() or any(sha(FOLDER / k) != v for k, v in report["files"].items()):
        raise ValueError("Different new queries")
    old, articles, pages, batches = docs.inputs(EARLIER)
    extra = read(FOLDER / "new.json")
    more = list(load_rows(FOLDER / "layouts.jsonl.gz", report["files"]["layouts.jsonl.gz"]))
    assert len(extra) == NEW and len(more) == NEW * 3 and len(old) == OLD
    tags = {r["packet"] for r in extra}
    assert len(tags) == NEW and h("".join(sorted(tags))) == report["addresses"]
    assert all(sha(FOLDER / p) == p for p in tags)
    return old + extra, articles, pages, batches + more


def query(joint, q):
    return docs.reopen(joint, FOLDER if q["index"] >= OLD else docs.FOLDER, q["packet"]).project()


def run(plan):
    start = perf_counter()
    cg = cpu()
    assert plan == SPEC and not FOLDER.exists() and not QUESTIONS.exists()
    b = bindings()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PRIVATE) as name:
        path = Path(name)
        report = make(path)
        assert bindings() == b
        path.rename(FOLDER)
    write(QUESTIONS, dict(**report, bindings=b, cost=receipt(cg, start)))
    print(
        "sealed", sha(QUESTIONS), report["questions"], report["over_limit"], report["over_full_budget"]
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
