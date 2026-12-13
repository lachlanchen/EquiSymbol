"""Separate requests and supervision targets for a transfer experiment with a fixed visual reader."""

from __future__ import annotations

from collections import Counter
from io import BytesIO
from time import perf_counter
from PIL import Image
from radial.stream_folio import Glyph
from radial.stream_shelf import normalized
from research import stream_boundary_panel as before
from research import stream_history_pairs as art
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha
from research.stream_shelf import reader, scan, SHELF
from research.stream_history_pairs import h, STAGES

PUB = before.PUB.parent / "question-transfer"
HOME = before.HOME.parent / "question-transfer"
PANEL = PUB / "selection.json"
INPUT = HOME / "inputs.json"
HOLD = HOME / "excluded.json"
TRUTH = HOME / "answers.json"
POLICY = "7902dfba6cde875d7b66ae60791901b79755f501df44dac9a9accd85976e76fd"
OLDER = "944ee1ac05f228a2688cff1c2e4610aad42dabf178672a4a22a2e63fac6f864a"
ILLUSTRATED = ("direct-zh", "direct-en", "drawing")
REGRESSION = "请解释水字的来历和读音，配上甲骨文和金文。"
# Templates in this module are confined to the held questions.
TYPED = (
    (
        "Could you trace how {t} came to look like it does now? Along with today's character and pinyin with tone I'd love to see the {a} form, then the {b} form.",
        "What would a dictionary say about {t}? I need the modern writing, pinyin with its tone, a picture of it in {a}, another in {b} and a note on how it was formed.",
        "Give the modern equivalent of {t} with its pinyin and tone. Could you put its {a} picture before the {b} one and explain where the character came from?",
        "For a talk about {t}, I need the modern character, pinyin showing the tone, pictures from {a} and {b} in that order, and its origin.",
        "Can we look at the history of {t}? Put the character and tone-marked pinyin on top and show these forms in sequence, {a} and {b}.",
        "With pictures of {a} then {b}, show how {t} developed. Include the current character and pinyin with its tone.",
        "I've been trying to work out how {t} was created. Which character is it and what's its pinyin, tone included? Show its {a} and {b} forms in that order.",
        "If I want to explain {t} to a friend, what is its origin? Supply the character as written now, pinyin with tone and its {a} and {b} images, in order.",
    ),
    (
        "{t}字是怎么一步步写成今天这样的？今字和带调拼音标一下，再按顺序贴出{a}、{b}的字形图。",
        "关于{t}我有点好奇，它为什么这样写？标出现在的字和带声调的拼音，再给我{a}和{b}的原图，顺序别换。",
        "能配图说一说{t}这个字的由来吗？写出今天用的字、带调的拼音。先看看{a}，再看看{b}。",
        "请把{t}在{a}和{b}里的样子依次画出来，附上现代汉字、带声调的拼音，顺带解释一下造字的缘由。",
        "我儿子问起{t}的来历。我需要现代字、标调的拼音，还有两张图，第一张是{a}，第二张是{b}。",
        "我对照着{a}和{b}想看懂{t}这个字怎么来的，能按这个顺序放出两幅原图，告诉我今天怎么写，拼音和声调是什么吗？",
        "有谁知道{t}字的演化过程？帮我注明本字、读音（拼音带调），然后依序列出{a}、{b}两种写法的图片。",
        "想看{t}字早期的模样，给我说说它的起源吧。附今字和带声调的拼音，再先后给张{a}和{b}的图。",
    ),
)
WORDS = (
    (
        "What is the earliest source of the English word {w}?",
        "How did {w} enter English?",
        "Do we have any idea which older words gave us {w}?",
        "I've always wondered why we say {w}. Can you trace its history?",
        "Does {w} go back to Latin or some other language?",
        "Would you walk me through the etymology of {w} please?",
        "Where would I have seen {w} used first, historically speaking?",
        "What do we know about {w} before it came into modern English?",
    ),
    (
        "能追溯一下{w}这个英文词的历史吗？",
        "说英语的人最早是从哪里借来的{w}？",
        "{w}有比较早的原形吗？想知道它怎么进入英语的。",
        "翻词典看到{w}，想了解它的出处。",
        "关于{w}的词源你能告诉我点什么？",
        "为什么英语里会用{w}这个词？它有什么来头？",
        "我想学习一下英文的{w}是怎样构成和演变的。",
        "请帮我找找英文里{w}最初的来源。",
    ),
)


def bindings():
    if not __debug__ or sha(PUB / "plan.md") != POLICY or sha(before.PANEL) != OLDER:
        raise ValueError("Reservation changed")
    prior = read(before.PANEL)
    assert prior["blocks"] == sha(before.HOLD)
    assert prior["bindings"] == before.bindings()
    return dict(
        policy=POLICY,
        prior=OLDER,
        previous=sha(before.HOLD),
        files={str(k): sha(k) for k in before.ASSETS + ["research/stream_question_transfer.py"]},
    )


def rejects():
    v = read(before.HOLD)
    earlier = set(read(before.OMIT)["images"])
    for panel in (before.PANEL, before.previous.PANEL):
        for row in read(panel)["illustrated"]:
            earlier.update([row["rgba"], *row["target_sha"]])
    return set(v["families"]), set(v["queries"]), set(v["unavailable"]), earlier


def next_drawings(shelf, blocked, pictures):
    old = set()
    accepted = []
    # The same calibration-first order as the preceding study.
    roster = art.roster("test")
    banned = {v["family"] for part in read(art.EXCLUDED)["splits"].values() for v in part["cases"]}
    banned.update(p.group for c in "山人日水明馬马保" if (p := shelf.lookup(c)))
    rows, counts = art.enroll(shelf, roster, banned)
    assert counts == before.previous.validate(before.previous.OLD)["initial"]
    with (art.TARGET / "test.bits").open("rb") as f:
        for r in sorted(
            rows, key=lambda r: int(h("illustrated-calibration-v1/" + r["family"])[:8], 16) % 20 != 0
        ):
            if r["family"] in blocked or r["family"] in old:
                continue
            origin, gold, metadata = art.make(shelf, f, len(accepted), r)
            chosen = [metadata["rgba"], *metadata["target_sha"]]
            if pictures.intersection(chosen):
                continue
            old.add(metadata["family"])
            pictures.update(chosen)
            accepted.append((origin, gold, metadata["rgba"]))
            if len(accepted) == 128:
                break
    return accepted


def typed(shelf, blocked, pictures):
    possible = []
    # Unlike a drawing request, a typed request consumes no input picture stage.
    for _, p in scan(SHELF / "fit.db"):
        c = p.head
        if len(c) != 1 or p.group in blocked or len(p.pictures) < 2:
            continue
        selected = art.choose(p, dict(c=c, stage=art.CATEGORIES.index("liushutong"), sha=None))
        if selected:
            reading, items = selected
            possible.append((h("new-typed/" + c), c, p.group, reading, items, h(p.text())))
    accepted = []
    used = set(blocked)
    for rank, c, family, reading, items, page in sorted(possible):
        if family in used:
            continue
        targets = []
        for item in items:
            with Image.open(BytesIO(shelf.picture(item))) as im:
                targets.append(Glyph.from_image(im).digest)
        if pictures.intersection(targets) or len(set(targets)) < 2:
            continue
        pictures.update(targets)
        used.add(family)
        accepted.append(
            (
                None,
                dict(
                    id=h("typed/" + c),
                    targets=targets,
                    raw={"c": c},
                    family=family,
                    rank=rank,
                    page=page,
                    mandarin=reading,
                    items=items,
                ),
                None,
            )
        )
        if len(accepted) == 128:
            break
    return accepted, len(possible)


def inputs(pin):
    if not pin or sha(PANEL) != pin:
        raise ValueError("Selection mismatch")
    meta = read(PANEL)
    assert meta["inputs"] == sha(INPUT) and meta["excluded"] == sha(HOLD)
    tasks = read(INPUT)
    for s, t in zip(meta["cases"], tasks, strict=True):
        assert all(s[k] == v for k, v in t["tag"].items())
        assert s["sha"] == h(t["body"].get("sentence", t["body"].get("question")))
        assert s["image"] == t["body"].get("rgba")
    return tasks


def main():
    t = perf_counter()
    cg = cpu()
    assert not PANEL.exists() and not HOME.exists()
    pins = bindings()
    blocked, q0, absent, used = rejects()
    questions = set(q0)
    cases = []
    payload = []
    truth = []
    photo = []
    images = []

    def add(kind, z, i, word, s, group, pic=None, **extra):
        tag = dict(route=kind, ordinal=i, language=z, group=group, view="drawing" if pic else "direct")
        assert s.isprintable() and len(s) <= 256 and s and h(s) not in q0
        if pic is None:
            assert h(s) not in questions, (kind, i)
        questions.add(h(s))
        body = dict(question=s, **before.previous.image(pic)) if pic else dict(sentence=s)
        payload.append(dict(body=body, tag=tag))
        cases.append(
            dict(
                **tag,
                title=h(word),
                sha=h(s),
                image=body.get("rgba"),
                index="test" if kind in before.ENGLISH else "fit",
                **extra,
            )
        )
        truth.append(word)

    with reader() as shelf:
        blocked.update(p.group for c in "山水鸟鳥保" if (p := shelf.lookup(c)))
        searches, inventory = before.natural(shelf, blocked, questions)
        for kind, items in searches.items():
            for i, ((rank, w, s, origin, addr, qid, rule, start), fam) in enumerate(items):
                if kind == "absent":
                    absent.add(h(normalized(w)))
                assert w == s[start : start + len(w)]
                blocked.add(fam)
                add(
                    kind,
                    "en",
                    i,
                    w,
                    s,
                    fam,
                    rank=rank,
                    origin=origin,
                    source_address=addr,
                    id=h(qid),
                    start=start,
                    rule=rule,
                )
        for origin, i, qid, s in before.real.records("zh"):
            hit = before.real.literal("zh", s)
            if not hit or h(s) in questions:
                continue
            w, idx, rule = hit
            pg = shelf.lookup(w)
            fam = pg.group if pg else h("missing-title/" + normalized(w))
            if fam in blocked or h(normalized(w)) in absent:
                continue
            blocked.add(fam)
            if pg is None:
                absent.add(h(normalized(w)))
            add(
                "dureader",
                "zh",
                inventory["dureader"],
                w,
                s,
                fam,
                origin=origin,
                source_address=i,
                id=h(qid),
                start=idx,
                rule=rule,
                listed=pg is not None,
            )
            inventory["dureader"] += 1
        print("search", inventory)
        pairs = next_drawings(shelf, blocked, used)
        blocked.update(g["family"] for _, g, _ in pairs)
        texts, eligible = typed(shelf, blocked, used)
        if len(texts) % 2:
            texts.pop()
        blocked.update(g["family"] for _, g, _ in texts)
        print("drawing", len(pairs), "typed", len(texts), eligible, flush=True)
        for kind, grouped in [("illustrated", pairs), ("typed", texts)]:
            for k, (picture, o, raster) in enumerate(grouped):
                i = len(photo)
                c = o["raw"]["c"]
                z = k % 2
                d = -1 if k % 2 else 1
                gold = dict(o, items=o["items"][::d], targets=o["targets"][::d])
                stages = [v["stage"] for v in gold["items"]]
                photo.append(gold)
                images.append(
                    dict(
                        id=o["id"],
                        family=o["family"],
                        ordinal=i,
                        cohort=kind,
                        stages=stages,
                        targets=gold["targets"],
                        source=raster,
                    )
                )
                for lang, route in enumerate(("direct-en", "direct-zh")):
                    a, b = [STAGES[v][lang] for v in stages]
                    form = TYPED[lang][(k + lang) % 8]
                    s = form.format(t=c, a=a, b=b)
                    add(route, ("en", "zh")[lang], i, c, s, o["family"], cohort=kind)
                    if picture and lang == z:
                        desc = ("the sign in the picture", "图中所示")[lang]
                        prompt = form.format(t=desc, a=a, b=b)
                        add(
                            "drawing",
                            ("en", "zh")[lang],
                            i,
                            c,
                            prompt,
                            o["family"],
                            picture,
                            cohort=kind,
                        )
                    if not picture and lang == 1:
                        neighbor = grouped[k ^ 1][1]
                        alt = neighbor["raw"]["c"]
                        add(
                            "substitute",
                            "zh",
                            i,
                            alt,
                            form.format(t=alt, a=a, b=b),
                            neighbor["family"],
                            pair=k // 2,
                        )
                if not picture:
                    neighbor = grouped[k ^ 1][1]
                    alt = neighbor["raw"]["c"]
                    for num, route in enumerate(("first", "last")):
                        sel = ("first", "second")[num] if not z else ("前", "后")[num]
                        q = (
                            f"Here are two characters, {c} and {alt}. Can you go into the history of the {sel} of them?"
                            if not z
                            else f"把{c}跟{alt}放在一起，我要了解其中{sel}一个字的来源，能讲一下吗？"
                        )
                        pick = neighbor if num else o
                        add(route, ("en", "zh")[z], i, pick["raw"]["c"], q, pick["family"], pair=k // 2)
        pool = before.lexical(blocked)
        for i, (rank, w, fam) in enumerate(pool[:128]):
            blocked.add(fam)
            for z, route in enumerate(before.ENGLISH):
                add(route, ("en", "zh")[z], i, w, WORDS[z][i % 8].format(w=w), fam, rank=rank)
    assert len({(m["sha"], m["image"]) for m in cases}) == len(cases)
    HOME.mkdir(parents=True)
    write(TRUTH, dict(words=truth, art=photo))
    write(INPUT, payload)
    write(HOLD, dict(families=sorted(blocked), queries=sorted(questions), unavailable=sorted(absent)))
    write(
        PANEL,
        dict(
            bindings=pins,
            cases=cases,
            art=images,
            counts=Counter(m["route"] for m in cases),
            search=inventory,
            available_word_families=len(pool),
            typed_eligible=eligible,
            pictures=len(pairs),
            typed=len(texts),
            duplicates=len(cases) - len({v["sha"] for v in cases}),
            excluded=sha(HOLD),
            inputs=sha(INPUT),
            truth=sha(TRUTH),
            cost=receipt(cg, t),
        ),
    )
    assert inputs(sha(PANEL)) == payload
    print(sha(PANEL), read(PANEL)["counts"])


if __name__ == "__main__":
    main()
