"""Generate compositional address exercises in both languages.

This module supplies training examples only. The model and its renderer
have no access to it. An exercise describes the position of an input cell
and names a subset of the six pictured slots in presentation order.
"""

from __future__ import annotations


def cases(s):
    return tuple(v.strip() for v in s.strip().split("|"))


NAMES = [
    [
        cases(
            "oracle bone|oracle bone|oracle bone script|oracle bones|oracle-bone script|oracle|oracle bone inscriptions|oracle-bone writing|oracle script|the oracle bones"
        ),
        cases(
            "bronze|bronze script|bronze inscriptions|bronze inscription|bronzes|bronze inscription|bronze writing|bronze characters|bronze ware"
        ),
        cases(
            "Spring and Autumn|Spring and Autumn script|Spring and Autumn period|Spring and Autumn writing|Spring and Autumn era"
        ),
        cases(
            "Warring States|Warring States script|Warring States period|Warring States writing|Warring States era"
        ),
        cases(
            "seal|small seal|seal script|small seal script|seal writing|seal script|small-seal script|small seals"
        ),
        cases(
            "clerical|clerical writing|clerical style|clerical script|official script|Han clerical script"
        ),
    ],
    [
        cases("甲骨文|甲骨文|甲骨文|甲骨|卜辞|甲文|甲骨刻辞|甲骨字"),
        cases("金文|金文|金文|钟鼎文|青铜器铭文|鐘鼎文|銅器銘文|青铜铭文|铭文"),
        cases("春秋|春秋文|春秋文字|春秋时期|春秋时代|春秋时期的文字"),
        cases("战国文字|战国文|战国|战国时期|戰國文字|戰國文|戰國|战国时代"),
        cases("篆文|小篆|篆书|小篆|篆體|篆書|小篆体|秦篆|篆体"),
        cases("隶书|隶书|隸書|汉隶|隶体|隶字|秦隶|隸體"),
    ],
]

# § is the single subject, even when that same scalar occurs elsewhere.
# ^ is an ordered sequence of field names. @ is a single unrequested alternative.
ALL = [
    cases("""
I want to see § through history|How did people write § in ancient China|How was § written through the centuries|Show all forms of §|Explain the origin of §|What is the origin of §|How did § evolve|§ across different periods|§, in historical order|Which earlier versions of § exist|Draw the full sequence for §|What do we know about §|§ from past to present|Could you trace §|What did § look like in the past|Tell me how § developed|Please illustrate the entire history of §|I want the complete set for §|Every known example of §, please|Can you look up §|Show § in the different scripts|Could I have the full chart for §|Display the old forms of §|I'd like to see all the earlier spellings of §|What pictures are available for §|How do the different versions of § look|How has § evolved|Show me the writing history of §|Give me a timeline for §|§ as written over time|Look up § in your catalogue|A few historical pictures of § would help|What does § mean|The earliest and latest known drawings of §, and everything in between|All the versions of § you have, please|Is there a way to find all available historical forms for §|I wonder what the Chinese word § used to look like
"""),
    cases("""
§字形演变|查一下§|告诉我§的来源|帮我找一下§的古文字|请展示一下§的演化历史|§字的由来|汉字§的起源|§是怎么来的|§在古代怎么写|§在不同朝代的写法|古代的§字长什么样子|可以看一下§的演变历史吗|§字从前怎么写|把§以前的样子都画出来|如何解释§的演变|§字是如何演化的|§的每一种写法我都想看看|以前人们怎么写§字|能给我看一看§的字形演化吗|从头到尾给我展示一下§|§的字源是什么|查§字的古今变化|帮我看看§的古字形|§字有哪几种早期字形|请从早到晚依次列出§的各期写法|你这里有§的全部字形吗|我对§的文字历史很感兴趣|我想看§的历史|把§的演变画出来|能列出§的各种古文字吗|§是啥意思|§以前都长什么样|§的写法如何变化|§字的演变过程是什么|让我看看§古时候的样子|幫我查查§的演變|給我看看§這個字的來歷|§的漢字演化
"""),
]

REQUEST = [
    cases("""
§ in ^|§ — ^|§ (^)|^ form of §|^ for §|§ as written in ^|Show § in ^|I want ^ for §|I want to compare ^ for §|How did people write § in ^|How was § written in ^|What is § in ^|Show me § on ^|Do you have § in ^|Would you show me ^ for §|Can I compare § in ^|Print pictures of § in ^|For §, find ^|Please show § in ^|I'd like just ^ for §|Display those forms of § in this order: ^|Please show the ^ examples of §|What would § be in ^|Can you give pictures for § in this order: ^|Compare the old forms of § (^)|What does § look like in ^|Could I see the ^ version of § please|I need images of §, specifically ^|Explain the origin of § and include ^|For § please give ^|Show the evolution of § in ^|Could you compare how § is written in ^|I want a picture showing § in ^|How do they write § in ^|Find examples of ^ for §|Look up § under ^|Can I have § in ^, in that order|How does the ^ style of § look|Only show ^ for §|Let me see the ^ form of §|Just ^ for §|Write § in ^, please|Give me the ^ representation of §|Under ^ find §|I would like ^, in order, for §|§, starting with ^|Could I look at ^ for §|Is there a drawing of § in ^|What can you tell me about the ^ forms of §|§ / ^|The ^ rendering of § please|I am only interested in § as it appears in ^|I was wondering if you could show me what § looks like in ^
"""),
    cases("""
§ ^|§的^|^§|§^|^的§|^中的§|写一下§的^|帮我找§的^图|帮我写出§的^|我想看§字的^|用^写§|请帮我查查^里的§|§写成^是什么样的|想看看§的^字形|把§的^放出来|§在^怎么写|写一下§在^的样子|能展示一下§的^吗|给我找个§的^写法|^是怎么写§字的|§的^怎么写|我想查一下^里的§字|能给我一张§字的^吗|只用^写§|§，要^|请用^写出§|查查^里怎么写§|我想知道§在^时的写法|§：^|把§写成^|请按顺序提供§字的^图片|帮我找一下§字在^的图|§字我想看看^版本|^里有没有§|就给我看§的^|我只想知道§的^形式|可不可以用^给我写一个§|写§，按^的顺序|把§的几种写法列一下：^|看^的§|比较§的^|§字在^中的字形是什么|想请你展示一下§，给出^|请说明§的来源并显示^|^的写法，§字|請寫出§字的^|可以看看^中的§字嗎|我要§的^字形|我想查§这个字，看看^怎么写|查询§字的^字形|§的^形式长啥样
"""),
]
EXCLUDE = [
    cases("""
§ in ^, not @|Not @, show § in ^|I want ^ and not @ for §|I do not want @. Show ^ for §|Only ^ for §, no @|The ^ version of §, please, not @|For § give me ^ instead of @|Show me § in ^ rather than @|I prefer ^ over @ for §|For § leave out @ and give ^|Do not show the @ form of §. Just ^|§ in ^, leaving out @|For §, skip @ and draw only ^|Skip @ and give me ^ for §|I prefer ^ to @ for §|I'd like the ^ form of § instead of the @ form|Between @ and ^, give me ^ for §|For §, of ^ and @ show ^|For §, show me ^. Omit @|Give the ^ form of §, please exclude @|I don't want @ for §, I need ^|I would like ^ for § without @|Show the character § only in ^. Do not include @|Could you drop @ and send ^ for §|Please give § in ^, but leave @ out|I'd prefer the ^ rather than the @ form of §|§ in ^ only. You can skip @|I'm looking for ^, not the @ version of §|§, no @ please. Just ^|Can I have § in ^, without @|For § I need ^. I don't need @
"""),
    cases("""
不要@，我要§的^|给我§的^，不要@|§的^，不是@|§要^，不用@|我想看§的^而不是@|不要放@，请放§的^|不看@，想看§的^|别给@，只要§的^|与其看@，不如给我看看§的^|§的@就不用了，想看^|给我§的^就好，别给@|只展示^的§，略过@|不要§的@，给我^|请忽略@，给出§的^|§只需要^，去掉@|§在^里的写法，不是@|想看§的^。不要给我看@|§：略过@，只看^|我要看§的^，@不用放|§的^和@，我只要^|显示§的^，不包括@|§的^，请省略@|§别给@，只要^|§的@和^中，只给我^|我要的不是@，是§的^|我只想看^，请把§的@去掉|§只看^。@先不看|相比@，我更想要§的^|§的@先不急，先给我^|请跳过@，用^写§|别放@，我想看§的^
"""),
]
PAIRS = [
    cases("""
Show § in A and then B|For §, A first and B second|First show § in A, then in B|Compare A and B for §|Give me A on the left, B on the right for §|For § put A before B|Show § side by side in A and B|How is § written in A compared to B|Let me see the A and B versions of §|I need a picture of § in A plus another in B|Start with A for § and add B at the end|Can you show § in A first and in B next|Two forms of § please. Begin with A and follow with B|For § I want an A illustration followed by a B illustration|Can you show § in A and B in that order|I'd like to see §, one version in A and another in B|First A of §, then B|Show the A version of § and then the B version|Please put the A and B pictures of § together|I want the character § with one picture in A and another in B|Could you give me the A drawing of §, then show B|I'd like to see the history of § with pictures for A and B|A followed by B for §|I'd like to see § in A before B
"""),
    cases("""
先写§的A，再写B|请先给我A里的§，再给B|用A和B各写一个§|§的A和B并排放|看看§，先A后B|把§的A、B依次给我|请比较§在A与B中的写法|A和B里的§分别是什么样|请给出§字的A再给B|给我两种§的写法，左边A右边B|能把§的A放在B前面吗|§的A在前，B在后|A写§，然后是B|我想看一下§，一张A，一张B|请给我§的第一种A，第二种B|给我看看§在A跟B里的样子|§的两张图，A和B，按顺序来|我想知道A到B的§字形变化|把A里的§字和B里的放在一起|给出§字的A写法，然后再贴张B|§用两种字体写给我，先A，再B|这次想比较一下A和B的§字|请分别打出§的A及B|先用A写§，然后用B再写一次
"""),
]
# Standalone subject in the preceding turn. The second turn includes no subject.
DETAIL = [
    cases("""
How was this written? Show A followed by B.|What was its original meaning? State the modern reading, then draw A and B.|What is this character? Please illustrate the A and B forms, with one image each, and explain its origins.|Can you give the modern glyph and reading? Include A first and B second, then give an English explanation of how it was formed.|I want an image in A and then B. Please write the Chinese character, add the complete Mandarin pronunciation including its tone, and describe the meaning in English.|Please show how it was written in A and B. What did it mean and how did it change?|I'd like its pinyin and an explanation of the origin, with the A version at the start and the B version at the end.|What is its name? Give the reading in Mandarin, one illustration for A and one for B. How did the character come to be used in Chinese?|Show the two drawings in this order, A before B. Include the present spelling with its tone and a summary of its history.|What is the history of this Chinese graph? Print it in modern script, with pronunciation, and give pictures of A then B. Please add the meaning, in English, according to the dictionary.
"""),
    cases("""
请告诉我这个字怎么念，给我看A和B，两张图。|这字怎么读？请按顺序画出A、B形式，再解释一下来源。|请提供它的现代读音和写法，附上A及B的字形。|能列出这个字的拼音和含义，先给我A的样本，再给B吗？|认一下这个字，给出带声调的拼音，列出A和B的原图，用英文解释。|请介绍它的起源。给我A和B的例子各一幅。|请用普通话标出这个字的读音，给出A在前B在后的两幅图片，解释字源。|告诉我这是什么字。我还想看看A和B中的不同写法。|帮我看这个字，把今天的字形和标出声调的汉语拼音写出来。贴上A和B的图像，然后用英文给出一个简短的解释。|请查它的来历，先写A，再写B。
"""),
]
PREFIX = [
    cases(
        "| | | | | | | |Hi, |Quick question. |I'm working on a history project. |I'm curious about something. |I'd like to know how the shape changed. |Pictures please. |I am learning Chinese. |Can you help? |Could you check this for me? |Hello, |Please, "
    ),
    cases(
        "| | | | | | | |你好，|查个字。|再帮个忙，|我在学汉字，|请帮我想一下，|我想了解一下，|请问，|请问|老师，|能不能帮个忙？|你好！|我今天想知道，|能帮我吗？"
    ),
]
SUFFIX = [
    cases(
        "| | | | | | | | |Thanks!|An illustration would be great.|Please keep the pictures in this order.|I need this for class.|I'd like to learn to read them.|Use the original drawings.|Could you also give the meaning in English?|Please show the pinyin too.|Tell me what it means.|What was its origin?|I'm looking for examples from the dictionary.|I would like one image of each."
    ),
    cases(
        "| | | | | | | | |谢谢。|多谢！|可以配图片吗？|能带上拼音吗？|我还想知道它的意思。|请附上简短的说明。|图的顺序不要变。|希望有字源解释。|我要用来学习。|最好是原图。|能不能用英文说明它的由来？|我想知道它的读音。"
    ),
]


def pair(q, labels):
    # Capital initials in ordinary English words are never part of a placeholder.
    import re

    return re.sub(r"(?<![A-Za-z])([AB])(?![A-Za-z])", lambda m: labels["AB".index(m[1])], q)


def slot_names(rand, want, lang):
    return [rand.choice(NAMES[lang][i]) for i in want]


def marker(rand, lang):
    return rand.choice(
        (
            cases(
                "§|§|§|§|the character §|the Chinese character §|the word §|the glyph §|‘§’|“§”|'§'|\"§\"|「§」"
            ),
            cases("§|§|§|§|§|§字|§这个字|“§”|「§」|『§』|这个§字|汉字§|「§」字"),
        )[lang]
    )


def make(rand, occupied, cc):
    lang = rand.randrange(2)
    kind = rand.choices(
        ("overview", "bare", "single", "pair", "list", "exclude", "detailed", "none"),
        (20, 2, 17, 19, 10, 18, 12, 2),
    )[0]
    n = rand.randint(2, 6) if kind == "list" else 2 if kind in ("pair", "detailed", "exclude") else 1
    req = rand.sample(range(6), n)
    names = slot_names(rand, req, lang)
    if kind == "bare":
        return "§", list(occupied), kind, lang
    if kind == "overview":
        q = rand.choice(ALL[lang])
        req = list(occupied)
    elif kind == "none":
        q = rand.choice(
            (
                cases(
                    "No pictures of §|Only the name § please|I don't want any drawings of §|Skip the pictures for §|§, no illustrations"
                ),
                cases("§不要图片|只查§的意思，不要图|§这个字不需要图|不用放§的字形图片|只要读音，§字"),
            )[lang]
        )
        req = []
    elif kind == "exclude":
        q = rand.choice(EXCLUDE[lang]).replace("^", names[0]).replace("@", names[1])
        req = req[:1]
    elif kind == "detailed":
        q = "§ " + pair(rand.choice(DETAIL[lang]), names)
    elif kind == "pair" and rand.random() < 0.66:
        q = pair(rand.choice(PAIRS[lang]), names)
    else:
        sep = rand.choice(
            [
                ", ",
                " / ",
                " and ",
                " and then ",
                " followed by ",
                " then ",
                " → ",
                " & ",
                ", then ",
                " plus ",
            ]
            if not lang
            else ["、", "与", "，", "和", "，然后是", "再到", "→", "及", "跟", "再看"]
        )
        q = rand.choice(REQUEST[lang]).replace("^", sep.join(names))
    assert q.count("§") == 1
    if kind != "detailed":
        q = q.replace("§", marker(rand, lang))
    if rand.random() < 0.56:
        p = rand.choice(PREFIX[lang])
        if p:
            q = p + ("" if lang else " ") + q
    if not q.endswith(("?", "？", ".", "。")):
        q += rand.choice(["", "?", ".", "?", ""] if not lang else ["", "？", "。", "？", ""])
    if rand.random() < 0.54:
        s = rand.choice(SUFFIX[lang])
        if s:
            q += ("" if lang else " ") + s
    if lang and rand.random() < 0.24:
        q = cc.convert(q)
    if not lang and rand.random() < 0.24:
        q = q.lower()
    return q, req, kind, lang
