"""Two-sided contexts without any question patterns from the search collections."""

from __future__ import annotations
from collections import Counter, defaultdict
from random import Random
import re

from radial.stream_shelf import normalized
from research.stream_phrase_requests import (
    frame,
    SEED,
    HAN,
    LABELS,
    partition,
    bucket,
    generate,
    extra,
    reader,
    scan,
    SHELF,
)
from research.stream_history_pairs import h

# Each is a pool of neighbouring words, never a response or inference rule.
LEFT = (
    "tell me how|when do we use|why would|what makes|how could|how did|how has|how does|is it true that|where was|whether|where did|where can|what's meant by|how long has|if I see|the meaning behind|the story behind|a history of|originally|the history of|the spelling of|the sound of|a question about|the name|where|the term|the old word|the symbol|we have|the written form|your entry for|more on|behind|I found|was|does|has|what does|please look at|do|why|this word|so|the English|write|older uses of|could|in|from|of|for|with|the|on|under|about|say|called|look into|see|look for|tell me about|the root|we say|for a word like",
    "以前看到|关于|例如|比如|这几个字中|我要问|想查|里面的|所谓|这个称呼|如何理解|称为|讲一下|那|这个词|名字|和|说明|写作|查阅|像|写成|英文|单词|这一个|念|文字|上面的|中的|对于|为什么|为什么说|怎么|词语|就是|说到|要看|名叫|根|遇见|按|汉字|文中|从|有个|一谈到|怎么解释|想知道|谁清楚|有没有人会写|有谁知道|古代的|有关|来讲讲|查一查|名为|词根|查|帮着解释",
)
RIGHT = (
    "means|is|a word|mean|used|has|in this case|in English|in the dictionary|historically|today|derives from|first used|from|originally meant|was pronounced|is written|came to be|was|made its way|to|of|can|could be used|got here|got its name|had a different meaning|once spelled|first appeared|is said|started|at first|developed|evolved|come from|came from|interesting|in the old days|used to be|as a name|as an adjective|or something|the right word|please|by itself|ever|pronounced|predates|the same|dates from|was originally|became|in a book|spelled|shown|defined|first|quoted|actually means|on this page|belong to|really|written|came into use|is supposed to mean|appeared in print|might have meant|and|now|for|while|a|as|was borrowed",
    "这个字|一词|一字|字|那个词|的用法|这个汉字|意思|指的是什么|是什么意思|怎么读|从哪里来|是从哪来的|在这里|当时|本来|最早|词条|最开始|一开始|是怎么|这个说法|早先|是啥意思|跟|为什么|解释|啥意思|后来|是不是|通常|是|这个词|的|里面|以前|和|的历史|开始|来源|读音|有什么|呢|出现|这条|怎么会|的字源|怎么写|有多早|这几个字|从前|曾经|起初|字形|这个称呼|到底|的来源|不是|现在|怎么来的|到底是什么|背后|的词根|在古代",
)
PREFACE = (
    "I want to know|I was wondering|Can you explain|Can we check|Could you tell me|I'd like to see|Have you any idea|I need to find out|Do we know|I'm thinking about|Tell me|I'm curious|Maybe you know|Please check|Someone asked|I often wonder|Do you happen to know",
    "请问|说来听听|我不清楚|想知道|能不能说一下|朋友想知道|方便的话|我很好奇|你知不知道|麻烦告诉我|我想了解|请教|我很好奇|看书时|查资料时|到底|能说一下|顺便问一下",
)
SOURCE_WORDS = (
    "read|check|see|try|refer to|please use|looking in|as described by|according to|look under|with|reading|go by|in",
    "查|去查|核对|照着|请看|使用|查阅|按照|查找|我想看|麻烦翻到|参考|在",
)
FIELD_WORDS = (
    "transcribe|quote|copy|return|write|tell me|give me|just|only|the listed|need|report|what is the|as recorded under|extract|fetch|look at",
    "摘录|我需要|列一下|就写|抄出|写|看一下|只需|贴出|给我|复制|给出|看|查一下|需要|只摘|直接取|原样抄|只抄",
)


def sample(bank, z, dev, rng):
    choices = bank[z].split("|")
    return rng.choice(choices[::3] if dev else choices)


def crop(text, z, rng):
    parts = list(text) if z else text.split()
    n = min(len(parts), rng.randint(3, 15) if z else rng.randint(1, 6))
    i = rng.randint(0, len(parts) - n)
    return ("" if z else " ").join(parts[i : i + n])[:45].strip()


def quotation(page, w, z, dev, rng):
    sec = rng.choice(page.sections)
    prompt = sample(SOURCE_WORDS, z, dev, rng)
    field = sample(FIELD_WORDS, z, dev, rng)
    a, b = LABELS[sec["source"]], rng.choice(list(sec["facts"]))
    if z:
        item = w + rng.choice(["", "条", "字", "一条", "的记录", "的条目", "那一项", "这个词", "一词"])
        slot = field + b + rng.choice(["", "的内容", "的值", "栏", "一项", "这个字段", "里的文字"])
        anchor = prompt + a + rng.choice(["", "里", "中", "里面", "的记录"])
        join = rng.choice(["", "，", "。", "，", " "])
        return join.join(rng.sample([item, slot, anchor], 3))
    item = (
        rng.choice(
            ["", "about ", "the record for ", "on ", "in the listing for ", "entry ", "for ", "under "]
        )
        + w
    )
    slot = (
        field
        + rng.choice([" ", " the "])
        + b
        + rng.choice(["", " value", " line", " field", " verbatim", " as given"])
    )
    anchor = prompt + " " + a
    return rng.choice([" ", ", ", ". ", " "]).join(rng.sample([item, slot, anchor], 3))


def make(page, k, z, dev, rng, dialogs, pool):
    w = page.head
    if rng.random() < 0.25:
        w = frame(rng, w)
    if k == 0 or rng.random() < 0.20:
        s = quotation(page, w, z, dev, rng)
        return s, "record_edges"
    sep = "" if z else " "
    start = sample(LEFT, z, dev, rng)
    end = sample(RIGHT, z, dev, rng)
    if rng.random() < 0.58:
        start = sample(PREFACE, z, dev, rng) + sep + start
    kind = "both_edges"
    if k == 2 or rng.random() < 0.38:
        # The spelling replaces a short span inside an unrelated context.
        # The surrounding words are training noise, never candidate answers.
        if pool and rng.random() < 0.58:
            family, s = rng.choice(pool)
            if family != page.group:
                kind = "book_insertion"
            else:
                s = ""
        else:
            s = ""
        if not s:
            s = rng.choice(dialogs[z])
            kind = "conversation_insertion"
        if rng.random() < 0.5:
            start = crop(s, z, rng)
        else:
            end = crop(s, z, rng)
    if rng.random() < 0.12:
        if rng.random() < 0.5:
            start = ""
        else:
            end = ""
    final = (
        rng.choice(("", ".", "?", "?", "!", " please.", "."))
        if not z
        else rng.choice(("", "。", "？", "，谢谢", "呢？"))
    )
    return sep.join(v for v in (start, w, end) if v) + final, kind


def collect(parts, blocked, held, missing):
    prior = {s: Random(SEED + j) for j, s in enumerate(parts)}
    current = {s: Random(239715 + j) for j, s in enumerate(parts)}
    dialogs = extra()
    noise = {k: [v[: len(v) // 10] if k == "dev" else v[len(v) // 10 :] for v in dialogs] for k in parts}
    pools = defaultdict(list)
    context = defaultdict(list)
    alphabet = {}
    counts = defaultdict(Counter)
    excluded = Counter()
    with reader(pictures=False):
        for i, (name, page) in enumerate(scan(SHELF / "fit.db")):
            if i % 50000 == 0:
                print("entries", i, flush=True)
            split = partition(page, blocked)
            if not split:
                continue
            dev = split == "dev"
            if h(name) in missing:
                excluded["matching_absent"] += 1
                continue
            assert name == normalized(page.head)
            keep = False
            han = len(page.head) == 1 and HAN.search(page.head) is not None
            cat = bucket(page)
            source = parts[split]
            counts[split]["eligible"] += 1
            words = pools[split, han]
            other = prior[split].choice(words) if words else ""
            words.append(page.head)
            n = (
                (8 if dev else 24)
                if page.pictures or han
                else 8
                if not dev and cat in ("books", "affixes")
                else 2
            )
            for q, s, kind, z in generate(page, n, han, other, prior[split], dev, noise[split]):
                keep |= source.push(page.group, q, s, page.head, cat, kind, z, alphabet, held)
            rng = current[split]
            initial = rng.randrange(2)
            n_extra = 8 if (not dev and (page.pictures or han or cat in ("books", "affixes"))) else 4
            for j in range(n_extra):
                z = (j + initial) % 2
                text, kind = make(page, j, z, dev, rng, noise[split], context[split, z])
                keep |= source.push(page.group, text, None, page.head, cat, kind, z, alphabet, held)
            counts[split]["represented"] += keep
            for s in page.sections:
                for v in s["facts"].values():
                    v = " ".join(v.split())
                    if len(v) < 10 or not v.isprintable():
                        continue
                    lang = int(bool(HAN.search(v)))
                    if not lang and len(re.findall(r"[a-zA-Z]", v)) < 10:
                        continue
                    if cat == "books" or len(context[split, lang]) < 8192 or rng.random() < 0.03:
                        context[split, lang].append((page.group, v))
                    break
    return alphabet, dict(
        entries=counts, excluded=excluded, noise={s: [len(context[s, z]) for z in (0, 1)] for s in parts}
    )
