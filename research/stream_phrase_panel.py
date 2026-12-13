"""Reserve new wording, sources, and previously failed prompts before supervision."""

from __future__ import annotations

from collections import Counter
import time
import re
from radial.stream_shelf import normalized
from research.stream_spot_panel import sealed as prior, OLD, VIEWS, ROWS as PRIOR_QUESTIONS
from research.stream_spot_data import PIN, sources
from research.stream_legend import read, sha, write
from research.stream_shelf import reader, scan, SHELF
from research import stream_history_pairs as old, stream_phrase_queries as real
from research.stream_history_pairs import STAGES, h
from research.stream_illustrated_panel import validate, partition, OMIT, LOCAL, PUBLIC, inputs
from research.emit_stream_inline import cpu, receipt

HOME = LOCAL / "phrases"
PUB = PUBLIC / "phrases"
PANEL = PUB / "selection.json"
PLAN = PUB / "plan.md"
CARDS = HOME / "questions.json"
KEY = HOME / "references.json"
BLOCK = HOME / "hold.json"
PROGRAM = [
    "research/stream_phrase_queries.py",
    "research/stream_phrase_panel.py",
    "research/stream_spot_panel.py",
    "research/stream_spot_data.py",
    "research/stream_illustrated_panel.py",
]
FIXED = "9fe3efd0efa42fa58074a704f7584709462477acf6b4895e72a7f624d90f360d"

# Fresh prompt families, fixed before new networks. No reference values.
ASKS = (
    (
        "{word} has me stumped. How do I say it, tone and all, and how was it formed? Put pictures of {a} and {b} in that order.",
        "If I'm studying the history of {word}, what do I need to know? Pinyin and tone as well please. Illustrate first with {a}, then {b}.",
        "I'd like to see examples from {a} and then {b}. The character I'm looking into is {word}. What gave it this form and what's the tone in pinyin?",
        "Reading with tone, history and pictures ({a}, {b} in sequence) please for {word}.",
        "Could you put the older shapes of {word} side by side? I mean {a} then {b}. Tell me the story and include its reading with a tone mark.",
        "The graph is {word}. Please show how it developed using one {a} image and one {b} image in that order, and spell it out in pinyin with the tone.",
        "Break down {word} for a new learner. What's its history? Give pinyin plus tone and pictures in order from {a} and {b}.",
        "I'm comparing {a} with {b} in that order. The one I'm curious about is {word}. Why was it written this way? Include images and tone-marked pinyin.",
    ),
    (
        "{word}字我不太懂，读第几声？能写出拼音，顺着{a}、{b}的次序配图讲讲是怎么造出来的吗？",
        "刚碰到{word}这个字，想知道它原来表示什么。请写出带调拼音，再按{a}和{b}的顺序找图解释。",
        "想看两种旧写法，{a}放前面，{b}放后面。我要问的是{word}。这个字的字源和拼音声调也说一下吧。",
        "讲一讲{word}吧，除了来龙去脉，我还想看图，{a}在先，{b}在后。读音要带声调。",
        "查一下{word}的读音和造字故事好吗？声调标在拼音上，配两张图，依次是{a}、{b}。",
        "想请教个汉字的演变和标调拼音，按顺序附上{a}和{b}的图。我问的是{word}字。",
        "看书看到{word}，音调和拼音是什么？能按{a}、{b}的顺序贴出字形，顺带聊聊它的起源吗？",
        "请先用{a}再用{b}来说明{word}字是怎么出现的，原图和带调读音都想看看。",
    ),
)
EN = (
    (
        "What do we know about where {w} came from?",
        "Do you know how the English word {w} developed?",
        "I'm curious about where the word {w} got its start.",
        "Where was {w} borrowed from originally?",
    ),
    (
        "英文单词{w}最早打哪儿来的？",
        "有没有人知道{w}一词的由来？",
        "查查{w}的词根和起源好吗？",
        "{w}这个英文词当初是怎么形成的呢？",
    ),
)


def revised(i, head, stages, english, next_head):
    z = i % 2
    k = i // 4 % 8
    name = ("the graph shown here", "图里这个字")[z]
    a, b = (STAGES[s][z] for s in stages)
    form = ASKS[z][k]
    image = (
        form.replace("{word}字", "{word}").replace("{word}这个字", "{word}").format(word=name, a=a, b=b)
    )

    def versus(first):
        prefix = (
            f"Between {head} and {next_head} I'm interested in the ",
            f"{head}、{next_head}，要查的是",
        )[z]
        position = (("first", "second"), ("第一个", "第二个"))[z][int(not first)]
        return prefix + position + (" character. What's its origin?", "的来历。")[z]

    return dict(
        direct=form.format(word=head, a=a, b=b),
        drawing=image,
        first=versus(True),
        last=versus(False),
        english=EN[z][i // 2 % len(EN[z])].format(w=english),
    )


def illustration_group(shelf, blocked):
    prior_cases = read(old.EXCLUDED)
    names = {r["family"] for v in prior_cases["splits"].values() for r in v["cases"]}
    names.update(p.group for c in "山人日水明馬马保" if (p := shelf.lookup(c)))
    rows, counts = old.enroll(shelf, old.roster("test"), names)
    assert counts == validate(OLD)["initial"]
    inventory = Counter()
    banned = set(read(OMIT)["images"])
    fit = {x["shape"] for x in old.roster("fit")}
    choices = []
    with (old.TARGET / "test.bits").open("rb") as fp:
        for m in rows:
            if m["family"] in blocked:
                inventory["blocked"] += 1
                continue
            page = shelf.lookup(m["raw"]["c"])
            assert m["raw"]["shape"] not in fit
            split = partition(page, blocked)
            assert split in ("dev", "fit")
            inventory[split] += 1
            choices.append((split, m))
        picks = []
        for part, m in sorted(choices, key=lambda x: x[0] != "dev"):
            i = len(picks)
            inp, key, record = old.make(shelf, fp, i, m)
            if any(v in banned for v in [record["rgba"], *record["target_sha"]]):
                inventory["collision"] += 1
                continue
            banned.update([record["rgba"], *record["target_sha"]])
            if i // 2 % 2:
                for v, k in (
                    (record, "answer_classes"),
                    (record, "target_sha"),
                    (key, "items"),
                    (key, "targets"),
                ):
                    v[k].reverse()
            assert key["targets"] == record["target_sha"]
            picks.append((inp, key, record, part))
            if len(picks) == 128:
                break
    return picks, inventory


def english_names(blocked):
    best = {}
    for name, page in scan(SHELF / "fit.db"):
        if partition(page, blocked) != "dev" or not re.fullmatch("[a-zA-Z]{3,24}", page.head):
            continue
        if any(
            s["head"] == page.head
            and s["source"] == "english-history"
            and s["facts"].get("origin")
            and "origin" not in s["abridged"]
            for s in page.sections
        ):
            assert name == normalized(page.head)
            row = (h("phrase-v1/" + name), page.head, page.group)
            best[page.group] = min(row, best.get(page.group, row))
    return sorted(best.values())


def image(x):
    return {k: x[k] for k in ("image", "source_sha", "rgba")}


def verify(pin):
    assert __debug__ and pin and sha(PANEL) == pin
    obj = read(PANEL)
    assert obj["program"] == {p: sha(p) for p in PROGRAM}
    assert obj["private"] == sha(CARDS) and obj["excluded"] == sha(BLOCK)
    assert obj["plan"] == sha(PLAN) == FIXED and obj["old"] == PIN
    prior(PIN)
    return obj


def prepare():
    start = time.perf_counter()
    env = cpu()
    assert __debug__ and sha(PLAN) == FIXED and not HOME.exists() and not PANEL.exists()
    original = prior(PIN)
    blocked, held = sources()
    fit_omit = set(blocked)
    pending = []
    manifest = []
    truth = []

    def add(route, z, i, group, q, img=None, **extra):
        assert q and q.isprintable()
        tag = dict(route=route, language=z, group=group, ordinal=i, view="drawing" if img else "direct")
        body = dict(question=q, **image(img)) if img else dict(sentence=q)
        pending.append(dict(tag=tag, body=body))
        manifest.append(dict(**tag, sha=h(q), image=img["rgba"] if img else None, **extra))

    with reader() as shelf:
        rows, counts = real.questions(shelf, blocked, held)
        for i, row in enumerate(rows):
            p = shelf.lookup(row["word"])
            assert row["query"][row["start"] : row["start"] + len(row["word"])] == row["word"]
            assert p.group not in blocked
            add(
                "search",
                row["lang"],
                i,
                p.group,
                row["query"],
                origin=row["origin"],
                script=row["script"],
                previous=partition(p, fit_omit),
                rank=row["rank"],
                rule=row["rule"],
            )
            blocked.add(p.group)
        group, inventory = illustration_group(shelf, blocked)
        assert group
        blocked.update(v["family"] for _, _, v, _ in group)
        en = english_names(blocked)
        assert len(group) <= 128 <= len(en)
        pub = []
        for i, (x, g, v, part) in enumerate(group):
            rank, title, family = en[i]
            assert family not in blocked
            blocked.add(family)
            donor = group[(i + 1) % len(group)][0]["typed"]
            assert donor != x["typed"] and v["family"] == shelf.lookup(x["typed"]).group
            qs = revised(i, x["typed"], v["answer_classes"], title, donor)
            assert tuple(qs) == VIEWS and len(set(qs.values())) == 5
            for k, q in qs.items():
                assert h(q) not in held
                add(
                    k,
                    v["language"],
                    i,
                    family if k == "english" else v["family"],
                    q,
                    x if k == "drawing" else None,
                )
            pub.append(
                {
                    k: v[k]
                    for k in (
                        "id",
                        "family",
                        "rgba",
                        "sha",
                        "original_source",
                        "original_class",
                        "answer_classes",
                        "target_sha",
                        "match_rank",
                    )
                }
                | dict(english_group=family, english_rank=rank, previous=part)
            )
            truth.append(dict(key=g, word=x["typed"], other=donor, english=title))
        old_sources = inputs(OLD, "reserve")
        for i, (r, v, x) in enumerate(
            zip(read(PRIOR_QUESTIONS), original["cases"], old_sources, strict=True)
        ):
            for k, q in r["questions"].items():
                assert h(q) == v["questions"][k]
                add(
                    "prior-" + k,
                    v["language"],
                    i,
                    v["english_group" if k == "english" else "group"],
                    q,
                    x if k == "drawing" else None,
                )
        for i, q in enumerate(
            (
                "山怎么读？请展示甲骨文和金文的原图，并解释字源。",
                "请解释水字的来历和读音，配上甲骨文和金文。",
            )
        ):
            word = ("山", "水")[i]
            page = shelf.lookup(word)
            assert (not page or page.group in blocked) and h(q) in held
            add(
                "browser",
                "zh",
                i,
                page.group if page else h("absent/" + word),
                q,
                available=page is not None,
            )
    assert len(set((d["route"], d["ordinal"]) for d in manifest)) == len(pending)
    assert len(set(d["sha"] for d in manifest if d["view"] != "drawing")) == sum(
        d["view"] != "drawing" for d in manifest
    )
    HOME.mkdir(parents=True)
    write(CARDS, pending)
    write(KEY, dict(real=rows, control=truth))
    write(BLOCK, dict(families=sorted(blocked), queries=sorted(held | {r["sha"] for r in manifest})))
    write(
        PANEL,
        dict(
            program={p: sha(p) for p in PROGRAM},
            original=real.ORIGINAL,
            private=sha(CARDS),
            key=sha(KEY),
            excluded=sha(BLOCK),
            old=PIN,
            plan=FIXED,
            cases=manifest,
            illustrated=pub,
            search=counts,
            inventory=inventory,
            available_en=len(en),
            groups=len(blocked),
            queries=len(read(BLOCK)["queries"]),
            resources=receipt(env, start),
        ),
    )
    verify(sha(PANEL))
    print("sealed", sha(PANEL), counts, inventory, Counter(v["previous"] for v in pub))


if __name__ == "__main__":
    prepare()
