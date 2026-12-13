"""Create visual span exercises. Original titles are the only targets."""

from __future__ import annotations
import re
from collections import Counter, defaultdict
import random

from radial.stream_codec import StreamCodec, USER, END
from radial.stream_dialogue import ID_MASK
from radial.stream_edition import CAPTIONS
from radial.stream_shelf import normalized
from research.stream_turns import read_index, read_tokens
from research.stream_legend import ROOT, ASSETS, EVIDENCE, sha, read
from research.stream_spot_data import SEED, examples, partition, bucket, HAN
from research.stream_shelf import reader, scan, SHELF, LABELS

SETS = (("curated", "assistant"), ("conversation", "belle"))


def extra():
    codec = StreamCodec.load(ASSETS / "bytes.json")
    noise = []
    for z, (domain, k) in enumerate(SETS):
        c = read(EVIDENCE / "chat" / (domain + ".json"))
        path = ROOT / "chat" / domain / k
        for ext in ("idx", "u16"):
            file = path / ("fit." + ext)
            if sha(file) != c["files"][k + "/" + file.name]:
                raise ValueError("Unverified dialogue")
        table = read_index(path, "fit")
        flat = read_tokens(path, "fit")
        unique = set()
        for record in table:
            start = int(record["offset"])
            seq = (flat[start : start + int(record["n"])] & ID_MASK).tolist()
            if USER not in seq:
                continue
            i = seq.index(USER) + 1
            clip = " ".join(codec.decode(seq[i : seq.index(END, i)]).split())
            if len(clip) < 10 or not clip.isprintable() or clip in unique:
                continue
            if z and len(HAN.findall(clip)) < 5:
                continue
            if not z and len(re.findall("[a-zA-Z]", clip)) < 10:
                continue
            unique.add(clip)
            if len(unique) >= 8192:
                break
        noise.append(sorted(unique))
        assert len(unique) > 500
    return noise


def bank(en, zh):
    return (en.split("|"), zh.split("|"))


LEAD = bank(
    "||My question is about|Can we go over|What about|Let's discuss|I just came across|Tell me more about|The entry I'm looking for is|I'm working on|Could you look into|How do you read|What do you call|How was|Do you know|I ran into|Have you seen|Explain|I have trouble reading|Could you break down|Could you clarify|The word in question is|Can I ask about|Please check|Please look up|What exactly is|I'm confused by|I encountered|Trace|Do you have the entry for|The one in my book is|I found|I'd like to understand",
    "||那|说起|帮忙看看|谈一谈|帮忙讲讲|我想学|查一下|能讲讲|能说说|说说|查|想问|我要问的是|今天读到了|有没有人了解|遇到一个|关于|刚看到|解释|给我讲解下|我指的是|讲下|麻烦说下|具体说说|能不能看看|读到|我这题是|想看看|我现在有个问题|我请教一下|想知道|想问下|想了解|说的是|我问|查查|书上碰到|求教|我在看|再讲一讲|想学学|好奇|请解释|讲一讲|问个|刚碰见|请问|单说|举个例子|搜一下|请讲解|先聊|可否解释|帮查下|问一下|请介绍|查个|怎么理解|我说|想查|例如|想请教|麻烦解释|字典里的|前面说到|我想知道|我看到|查字典|给我解释|能给我看看|有人知道|你了解|查阅",
)
ENDINGS = bank(
    "||please|if possible|in English|on the page|in the dictionary|by itself|as a word|again|for me|and its history|in writing|in that text|here|one more time|as it occurs here|in Mandarin|in depth|from that period|in detail|on its own|with a picture|in its original form|for this lesson",
    "|呢|呀|吧|可以吗|行不行|怎么样|的读法|的读音|的来源|这个字|的字源|在古代怎么用|具体指什么|是怎么变的|怎么回事|指什么|啥意思|啥含义|有什么来历|的由来|的历史|是怎么造的|的造字原理|是什么意思|的演变|以前怎么写|怎么读|的演变史|字源|是什么|是什么含义|是怎么形成的|是什么意思啊|说的是什么|代表什么|字形变迁|的拼音和意思|的本义|从哪来|的来历|的起源|的本意|读什么|表示什么|从哪来的|的原意|的拼音|这个说法|这个词语|最早的含义|意思是啥|是个啥|用英语怎么说|的历史演变|出自哪里|怎么来|是怎么来的|怎么念|出处|怎么拼|的写法|怎么解释|原本怎么写|最早的写法",
)
EXTRAS = bank(
    "What is its history|Put the tone on the right letter|Where did it begin|Pictures would help|Include a pronunciation|Show the source|Thanks|The meaning matters most|Why is it written that way|I want to understand this|What is the story|What does it mean|I'm still learning|Keep it short|A written example would help|What was it like originally|How is it pronounced|Include pinyin|My textbook doesn't explain it|Where can I find it|Describe its structure|Can you show a diagram|Give me its roots|How does it work|How did people used to write it|Can you explain",
    "举个例子|讲具体点|能教我吗|我没学过|顺便也说下声调|配原图|带拼音|用图说明一下|听不明白|我想学汉字|想了解一下|有谁能告诉我吗|谢谢|谢谢你|有点好奇|标声调|麻烦附上拼音|写下读音|可以的话|只要写法|给我图|找一下原文|这是什么读音|有古文字的图吗|用中文回答|能解释一下吗|最早怎么写|读音不好记|字形怎么变的|请写出读音|附带图片|有历史典故吗|怎么拼|要带声调|能标调吗|附上演变图|这是我的问题|麻烦解释来历|读音带调|我想学它的历史|讲给孩子听|还需要字源|有多少种写法|把历史也说说",
)
SEMANTIC = bank(
    "define @|@ definition|@ meaning|what @ means|how is @ pronounced|what does @ mean|etymology of @|meaning of @|definition for @|what is a @|@ pronunciation|the definition of @|how to spell @|what word means @|origin of @|what is the meaning of @|synonym for @|definition @|@ synonyms|definitions of @|what does the word @ mean|how do i spell @|@ etymology|@ in english|@ origin|how to pronounce @|antonym of @|where did @ come from|what is @|word @ meaning",
    "@是啥|@的解释|@的含义|@读什么|@的意思是什么|@怎么写|@怎么念|英文@翻译|@啥意思|@出自哪里|@怎么读啊|@字的拼音|@是什么词|@用英语怎么说|@的英文|@的近义词|@的意思|@是什么意思|@读音|@怎么读|@中文意思|@的定义|@什么意思|@的由来|@怎么理解|@的读音|@发音|@含义|@中文解释|@字典解释|@的英文是什么|什么是@|@的拼音是什么|@的意思是",
)


def draw(rng, words):
    return rng.choice(words.split("|"))


def frame(rng, s):
    if rng.random() < 0.66:
        return s
    pair = rng.choice(('""', "''", "“”", "‘’", "「」", "『』", "《》", "()", "（）", "【】", "[]"))
    return pair[0] + s + pair[1]


def weighted(items, rng, dev):
    return rng.choice(items[1::3] if dev else items)


def request(focus, z, han, dev, rng):
    paper = frame(rng, focus)
    space = " " if not z or rng.random() < 0.11 else ""
    prefix = weighted(LEAD[z], rng, dev)
    tail = weighted(ENDINGS[z], rng, dev)
    if han:
        if z and rng.random() < 0.64:
            paper += draw(
                rng, "字|字|字|字|这个字|这一个字|这字|这个汉字|这个字儿|这个字的意思|一字|这个汉字"
            )
            if tail.startswith("字") or tail.startswith("这个字"):
                tail = tail[1:] if tail.startswith("字") else ""
        elif z and rng.random() < 0.25:
            prefix += draw(rng, "汉字|汉字|字|一个字|中文字")
        elif not z and rng.random() < 0.38:
            prefix += draw(
                rng, " the character| the graph| the Chinese word| the symbol| Chinese| the glyph"
            )
    elif rng.random() < 0.25:
        prefix += draw(
            rng,
            " the term| the word| the root| the affix| the English word"
            if not z
            else "英文|英文词|单词|英语|词语|词|英语|词根|词缀|英文单词",
        )
    return space.join(k for k in (prefix, paper, tail) if k)


def clause(rng, z, dev):
    a, b = (CAPTIONS[k][z] for k in rng.sample(list(CAPTIONS), 2))
    if rng.random() < 0.52:
        return weighted(EXTRAS[z], rng, dev)
    if z:
        return (
            draw(
                rng,
                "先给我看|附图|我要|想看看|参考一下|给我|对比|找出|举个例子要有|配上|顺序是|依次给出|从|先|先上|请按|配两张图|",
            )
            + a
            + draw(rng, "，再看|和|、|到|，再来|然后|再|与|在前，|接着")
            + b
            + draw(rng, "|的图|的例子|的写法|图片|放后面|按此顺序")
        )
    return (
        draw(
            rng,
            "Show|Include|Attach|First|I need|Compare|Two pictures from|I'm studying|Find me|Examples from|I'd like|Pictures from",
        )
        + " "
        + a
        + draw(
            rng,
            " before | then |, later | followed by | and | and then | or | through | versus |, next ",
        )
        + b
        + draw(rng, "| in that order| pictures| images| examples| as illustrations| in pictures")
    )


def punctuation(rng, z):
    return draw(
        rng, "。|，|，|？|。|，|？|吧。|，|、|！| " if z else ". |, |. |? |? |, |. | and | — |! | "
    )


def surround(q, z, dev, rng, bank, small=False):
    if small and rng.random() < 0.48:
        return q
    for _ in range(rng.choice((1, 1, 2) if small else (0, 1, 1, 2, 2, 2, 3, 3, 4))):
        if rng.random() < 0.115:
            line = rng.choice(bank[z])
            size = rng.randint(2, min(35, len(line)))
            start = rng.randint(0, len(line) - size)
            extra = line[start : start + size]
        else:
            extra = clause(rng, z, dev)
        q = extra + punctuation(rng, z) + q if rng.random() < 0.41 else q + punctuation(rng, z) + extra
    if rng.random() < 0.87:
        q += draw(rng, "?|?|.|!||." if not z else "？|?|。|！||呢|。")
    return q


def versus(w, other, z, rng):
    n = rng.randrange(2)
    a, b = (frame(rng, s) for s in ((w, other) if n == 0 else (other, w)))
    if z:
        value = rng.choice(
            (
                ("第一", "第二"),
                ("前", "后"),
                ("前面那", "后面那"),
                ("左边一", "右边一"),
                ("头一", "后一"),
                ("第一", "第二"),
            )
        )[n]
        lhs = (
            draw(rng, "|我看到了|给你|两个字|我有|这里是|请比较|书上是|有|来看|同时查|你看|请看")
            + a
            + draw(rng, "、|，|和|跟|与|、| 及 |或|和")
            + b
            + draw(rng, "|两个字||这俩|这两个词|这两个字")
        )
        rhs = (
            draw(
                rng,
                "我只要|查|只看|解释|注意是|我想知道|只介绍|要找|看|告诉我|我要问|想了解|请查|想知道|说下|讲讲|我说|分析|翻译|说的是",
            )
            + value
            + draw(
                rng,
                "个|个字|个词|项|个的解释|个的意思|个的历史|个的读音|个的起源|个怎么读|个的字源|个的含义|一个|个的来历",
            )
        )
    else:
        lhs = (
            draw(
                rng,
                "|We saw |Consider |Take |Look at |Given |I found |Here are |I have |Think of |I came across |Which of |I've seen |We have |It's |Two words, |I'm comparing ",
            )
            + a
            + draw(rng, " vs. | and | / | or |, | and | or | with |, then ")
            + b
        )
        value = rng.choice(
            (("first", "second"), ("former", "latter"), ("left", "right"), ("first", "second"))
        )[n]
        rhs = (
            draw(
                rng,
                "Could you give|I need|I want|Read|Tell me about|I mean|Explain|What's|Look up|Trace|Give the origin of|Check|Please get|I'm after|Read about|Can you show|I'd like|I'm asking about|Only take|Focus on",
            )
            + " the "
            + value
            + " "
            + draw(
                rng, "word|character|item|name|term|one|one|one's history|one's meaning|of the two|entry"
            )
        )
    return lhs + punctuation(rng, z) + rhs if rng.random() < 0.86 else rhs + punctuation(rng, z) + lhs


def quote(page, z, rng):
    section = rng.choice(page.sections)
    source = LABELS[section["source"]]
    key = rng.choice(list(section["facts"]))
    word = frame(rng, page.head)
    ask = draw(
        rng,
        "Copy|Fetch|Cite|Use|Look for|Find|Consult|Read|Report|Return|Tell me|Look up|Check"
        if not z
        else "请查|摘录|只写|引用|在|翻看|请找到|帮忙查|我问|查|请抄|抄出|找|复制|能否查",
    )
    if z:
        w = word + draw(rng, "|一项|的注解|这个词|那条|这个字|的条目|这一条|条下")
        f = (
            draw(rng, "我要|给我|请抄|摘取|只要|请查|返回|抄下|请看|请把|找出|只抄|看看|告诉我|看")
            + key
            + draw(rng, "|的值|的内容|怎么写|字段|一栏|里面的文字|的表述|怎么说|的原文|部分")
        )
        name = (
            draw(rng, "查|按|根据|在|参照|依据|照着|用|从|对照|去看|到|")
            + source
            + draw(rng, "里|的记载|之中|中|上|中的记录|")
        )
        core = rng.choice(
            (
                ask + w + "，" + name + f,
                name + ask + w + "的" + key,
                ask + w + "在" + source + "的" + key,
                ask + w + "，" + f + "，" + name,
                source + "里" + ask + w + "，" + f,
                name + "帮我找" + w + "，" + f,
                ask + w + "的" + key + "，" + name,
                ask + source + "中的" + w + "，" + f,
                "关于" + w + "，" + name + "，" + f,
                "我想查" + w + "这项，" + name + "，" + f,
            )
        )
        return core + draw(
            rng,
            "。|，不必解释。|，只要这一段。|，不要说明。|，请准确照抄。|？|，限原文。|，只给值。|，完整复述。|，列出原文。|。",
        )
    field = (
        draw(rng, "section |the |its |value of |the field |the passage on |line |the printed |") + key
    )
    core = rng.choice(
        (
            f"{ask} {field} for {word} in {source}",
            f"{ask} {word} in {source} and give {field}",
            f"{ask} {source} for {word} and report {field}",
            f"{ask} {word} under {source}, {field}",
            f"For {word} please give {field} from {source}",
            f"About {word}, I only need {field} as given in {source}",
            f"{ask} {source}. The head is {word}. What is {field}",
            f"On {word} I need {field} in {source}",
            f"{ask} the entry {word}. Give {field} from {source}",
            f"{ask} {word} and tell me {field} in {source}",
            f"{ask} {word} according to {source}, just {field}",
            f"{ask} {source}'s entry for {word}. I want {field}",
        )
    )
    return core + draw(
        rng,
        ".| please.|. Exact quotation only.|. Use that wording.|?| only.|. No paraphrase.|. Just the entry.|. Nothing else please.",
    )


def generate(page, n, han, other, rng, dev, noise):
    w = page.head
    start = rng.randrange(2)
    for k in range(n):
        z = (start + k) % 2
        a = rng.random()
        if a < (0.14 if not dev else 0.08):
            yield next(examples(page, 1, other, rng))
        elif a < 0.30 and other and normalized(other) != normalized(w):
            yield surround(versus(w, other, z, rng), z, dev, rng, noise, True), None, "two", z
        elif a < 0.52 or (k == 0 and not han and a < 0.7):
            yield quote(page, z, rng), None, "quoted", z
        elif a < 0.63:
            text = draw(
                rng,
                "the pictured character|this symbol|this sign|the supplied image|this glyph|the graph in my photo"
                if not z
                else "图上的这个字|这张图|这个符号|图片中的字|这个字|图中所示|照片里的字",
            )
            yield surround(request(text, z, han, dev, rng), z, dev, rng, noise), w, "image", z
        elif a < 0.755 or (not han and a < 0.81):
            text = weighted(SEMANTIC[z], rng, dev)
            if not z and rng.random() < 0.3:
                text = text.capitalize()
            yield (
                surround(text.replace("@", frame(rng, w)), z, dev, rng, noise, True),
                None,
                "meaning",
                z,
            )
        else:
            yield surround(request(w, z, han, dev, rng), z, dev, rng, noise), None, "extended", z


def collect(parts, blocked, held):
    rngs = {k: random.Random(SEED + j) for j, k in enumerate(parts)}
    bank = extra()
    noise = {k: [v[: len(v) // 10] if k == "dev" else v[len(v) // 10 :] for v in bank] for k in parts}
    pools = defaultdict(list)
    alphabet = {}
    eligible = Counter()
    represented = Counter()
    with reader(pictures=False):
        for i, (name, p) in enumerate(scan(SHELF / "fit.db")):
            if i % 50000 == 0:
                print("pages", i, flush=True)
            split = partition(p, blocked)
            if not split:
                continue
            assert name == normalized(p.head)
            dev = split == "dev"
            rng = rngs[split]
            eligible[split] += 1
            cat = bucket(p)
            han = bool(len(p.head) == 1 and HAN.search(p.head))
            pool = pools[split, han]
            other = rng.choice(pool) if pool else ""
            pool.append(p.head)
            keep = False
            if p.pictures or han:
                count = 8 if dev else 24
            else:
                count = 8 if not dev and cat in ("books", "affixes") else 2
            for q, s, kind, z in generate(p, count, han, other, rng, dev, noise[split]):
                keep |= parts[split].push(p.group, q, s, p.head, cat, kind, z, alphabet, held)
            represented[split] += keep
    return alphabet, dict(
        heads=eligible, represented=represented, fragments={k: [len(v) for v in noise[k]] for k in noise}
    )
