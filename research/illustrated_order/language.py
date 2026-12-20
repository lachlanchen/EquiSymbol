"""Fitting request families. Never imported by the deployed networks."""

from __future__ import annotations
import re
import unicodedata

from research.visual_focus import questions
from research.visual_library.phrasing import marked
from research.script_history import pages
from . import requests


def choices(line):
    return tuple(line.split("|"))


PREFACES = (
    choices(
        "|||Can you help me? |I'm looking up a word. |Here's my question. |I'm studying Chinese. |In this book, |Please, |For my notes, |I'm making a chart. |Hello, "
    ),
    choices(
        "|||我有点好奇，|打扰了，|你能帮忙吗？|看这本书的时候，|我在学习古文字。|查字典时有个疑问。|我想知道，|想请教一下，|你好，|请帮我，"
    ),
)

ACTION = (
    choices(
        "Display|Find|Show|I'd like|Draw|Lay out|Bring up|Could you give me|Could I look at|I need|Illustrate|Send me|I'd like to study|Please sketch|Can we see|I want|Can you show me|List|I want to see|Can I have|Print|I would love to see|Trace|I'm interested in|Could I have|Arrange"
    ),
    choices(
        "请|想|给我|能不能|麻烦|我打算|试着|希望|可以|我想|帮我|有空的话请|能否|让我|能|可以帮我|方便的话请|请你"
    ),
)

OBJECT = (
    choices(
        "how @ used to be written|all forms of @|the evolution of @|the changing forms of @|the historical shapes of @|a history of @|how @ looked in each age|all of the scripts for @|the different stages of @|a timeline for @|all the written forms of @|the development of @|each way of writing @|every version of @|all the variations of @|the complete set of @ drawings|each picture you have of @|the series for @|@ at different times|the stages of @ in pictures|@ in its different forms|@ as written in different periods|what @ looked like over time|@ as it was written through the centuries|@ through the ages|a visual record of @"
    ),
    choices(
        "@字的各种古文字|@字形的变化|@的各代写法|不同年代的@字|@的历代字形|@字怎样演变|@怎么写成今天的样子|@的不同样式|@的整个演变史|@各个阶段的图形|@的历史字形|@字的来龙去脉|@的演变图片|@的历史|@所有的字形|@的变化过程|@在古今的写法|@的演进过程|@的历代书写形式|不同年代书写的@|@的古文字样本|不同时期的@字|各个时期怎么写@|@在各朝代的写法|@的演化|@的演化过程|@字什么时候怎么写的|@的演变历程"
    ),
)

STANDALONE = (
    choices(
        "Can I see the changes in @|How has @ evolved|How does the character @ change|How did the writing of @ change with time|How did people write @|How has @ been written at various times|How did @ get its shape|How does @ look over the years|What were all the ways to write @|What are the old and new shapes of @|What older forms of @ are in the book|How has @ changed|How did scribes mark @ in different times|What is the history of the script for @|What did @ become|What is the evolution of @|@ in each of its forms|@ across time|History of the character @|Have you got a timeline for @|What's the story of @ in pictures|How do you write @ in all the old scripts|How did @ develop through history"
    ),
    choices(
        "@这个字有哪几种写法|@是怎么演变过来的|能看到@的演变吗|想看@在不同年代是什么样子|@历代的写法可以看一下吗|@在各朝代的图形是怎样的|@的古文字都有哪些|@的古今字形有什么不同|@有哪些历史上的写法|以前的人是怎么写@这个字的|过去的@和现在有什么区别|@的写法有什么变化|@这个汉字怎样演化|@演变过程|@演变图|@的各种字形|@的演变|@字的历史演变过程|请给出@的演变图|古代的@有几种写法|@各时期的样子能展示一下吗|我想看@怎么一步步变化"
    ),
)

QUALIFY = (
    (
        choices(
            "oldest first|starting at the earliest stage|the earliest example first|starting with the early ones|early to late|in chronological order|in order of age|from the first to the last|in time order|in forward order|from ancient times to the present|going forward|old to new|from the beginning|beginning at the start|from old to recent|oldest to newest|working towards the present|from the earliest to the latest|early forms first|older ones first|early ones to the left|the oldest on the left|the early forms on the left|the older drawings first|recent ones at the end|starting with the earliest ones|in order|from early forms onwards|moving on from the first period|going through history|earlier on the left|put the newest one last|leave the latest for last"
        ),
        choices(
            "newest first|starting at the latest stage|latest drawing first|starting with the most recent ones|late to early|in reverse chronological sequence|in descending order by date|from the last one to the first|in reverse time order|in reverse|in reverse order|going backwards|backwards|new to old|from the end|beginning at the end|from recent to old|newest to oldest|working back to the beginning|from the latest to the earliest|late forms first|later ones first|late ones to the left|the newest on the left|the late forms on the left|the newer drawings first|older ones at the end|starting with the latest ones|in backwards order|from late forms back|moving back from the latest period|going back through time|later on the left|put the oldest one last|leave the earliest for last|ending with the earliest version|in reverse historical order|start with the last one|please reverse the order|please go back in time|the earliest last|oldest last|go backwards in time|the newer ones go first|from today back to the beginning|reverse the whole series|start at the most recent|show a reverse timeline|begin with the latest period"
        ),
    ),
    (
        choices(
            "从前到后|从旧到新|按照时间顺序|从古到今|从远到近|从早到晚|依照演化顺序|从古代到现代|较早的放前面|年代早的在前|按年代正序排列|从第一种开始|早期字形在左|左边是比较早的|先给古代的|最早的在前面|越早的越靠左|依次排开|按时间先后排列|正序展示|按年代排列|从头开始|先写最早的|自古至今|古今顺排|从最早开始|从早期开始|先给我早期的|早期的放左边|先展示以前的|把最后一种放末尾|最晚的写法放最后|先秦的写法在前面|从初期到后期"
        ),
        choices(
            "从后到前|从新到旧|按年代倒序|时间倒序|从今到古|由近到远|从晚到早|按照逆序|从现代往古代|较晚的放前面|年代晚的在前|按年代逆序排列|从最后一种开始|后期字形在左|左边是比较晚的|先给现代的|最晚的在前面|越晚的越靠左|倒着排开|从后往前排列|倒序展示|按年代倒排|从最后开始|先写最近的|由今及古|古今倒排|从最晚开始|从晚期开始|先给我晚期的|后期的放左边|先展示后来的|把第一种放末尾|最早的写法放最后|倒过来|反着给我看|麻烦倒着看|把早期的留到最后|按逆序呈现|由晚及早|先近后远|倒着写|先晚后早|最古老的写法放最后|先放后面的|倒过来排列|按相反的顺序|请倒过来展示|把最早的放到末尾|最近的放最前|从最末期往回看|从后往前|后来出现的排左边|从晚到早倒着来|先从最近的开始|从近代往回排|由后向前|左边是后来的|倒过来给我|把顺序反过来"
        ),
    ),
)


def normalize(s):
    return re.sub(r"[^\w@]", "", unicodedata.normalize("NFKC", s).casefold())


RESERVED = {
    normalize(r.replace("{h}", "@"))
    for forms in (pages.REVIEW, requests.QUESTIONS)
    for lang in forms.values()
    for group in lang
    for r in group
}
RESERVED.update(
    map(
        normalize,
        (
            "我想看看@字从早到晚的字形演变。",
            "Show how @ changed over time, beginning with the most recent form.",
        ),
    )
)


def custom(zh, reverse, rng):
    if rng.random() < 0.1:
        return rng.choice(pages.TRAIN[("en", "zh")[zh]][reverse]).replace("{h}", "@")
    subject = rng.choice(OBJECT[zh])
    if rng.random() < 0.4:
        root = rng.choice(STANDALONE[zh])
    elif zh:
        root = (
            rng.choice(ACTION[1])
            + rng.choice(
                choices(
                    "看看|展示|列出|显示|了解|发一下|画出|排一排|找出|看一看|说说|给出|给我看|看下|用图片展示|写一下|查看"
                )
            )
            + subject
        )
    else:
        root = rng.choice(ACTION[0]) + " " + subject
    before = rng.choice(PREFACES[zh]) if rng.random() < 0.4 else ""
    punctuation = (
        rng.choice(("？", "。", "。", ""))
        if zh
        else rng.choice(("?", "?", ".", ".", ""))
    )
    if not reverse and rng.random() < 0.45:
        return before + root + punctuation
    qualifier = rng.choice(QUALIFY[zh][reverse])
    sep = (
        rng.choice(("，", "。", "。请", "，请", "，麻烦", "，要", "？", ""))
        if zh
        else rng.choice((", ", ". ", ", please ", "? ", " "))
    )
    if rng.random() < 0.32:
        root, qualifier = qualifier, root
        sep = "，" if zh else ", "
    if not zh and sep in (". ", "? "):
        qualifier = qualifier[0].upper() + qualifier[1:]
    return before + root + sep + qualifier + punctuation


def positive(head, zh, reverse, rng):
    for _ in range(100):
        pattern = custom(zh, reverse, rng)
        if normalize(pattern) in RESERVED:
            continue
        wrapper = rng.choice(
            (
                "@",
                "@",
                "@",
                marked("@", 1, zh),
                marked("@", 2, zh),
                "「@」" if zh else "the character @",
            )
        )
        pattern = pattern.replace("@", wrapper)
        if normalize(pattern) in RESERVED:
            continue
        assert pattern.count("@") == 1
        return pattern.replace("@", head), pattern.index("@"), 2 if reverse else 1
    raise ValueError("Unresolved question")


def negative(row, j, rng):
    head = row["title"]
    sign = row["pool"] == "sign"
    if j < 2:
        s = row["questions"][j]["text"]
        # Resolve the actual marked address from the question format.
        if not sign or s.count(head) == 1:
            return s, s.index(head) if sign else None, 0
    zh = j % 2
    if not sign:
        s, _ = questions.format_new(head, False, zh, rng)
        return s, None, 0
    # Named operations must stay under the original reader's control.
    name = "@" if rng.random() < 0.75 else marked("@", rng.randrange(4), zh)
    if zh:
        target = rng.choice(
            choices(
                "甲骨文|篆书|甲骨文和金文|金文及其读音|读音|拼音|造字法|释义|古文字本义|英文解释|词典释义|部件|篆书和隶书|甲骨文和篆文|春秋时期的写法|结构|英文意思|字形分析"
            )
        )
        s = (
            rng.choice(
                choices("请告诉我|我想了解|给出|写出|给我看|画出|能告诉我|我想看")
            )
            + name
            + rng.choice(("字的", "的"))
            + target
            + rng.choice(("。", "，谢谢。", "？"))
        )
    else:
        target = rng.choice(
            choices(
                "the seal script|the reading|the pronunciation|the definition|the original meaning|a common usage|the oracle form|the oracle and bronze forms|bronze followed by seal script|the structure|the source|the etymology|the number of strokes|the pinyin and the English translation|the Shang writing|the meaning and pinyin"
            )
        )
        s = (
            rng.choice(
                choices(
                    "Show me|What is|Please give me|How do I find|I want to see|I'd like to know"
                )
            )
            + " "
            + target
            + " of "
            + name
            + rng.choice((".", "?", " please."))
        )
    return s.replace("@", head), s.index("@"), 0
