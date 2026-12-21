"""Training text only. The registered test frames live in a separate module."""

from functools import lru_cache
from itertools import product

from research.visible_subject import sentence_frames

# One mark can occur unquoted and inside other Han text.
PLAIN = (
    "@作什么解释",
    "@的普通话读法是什么",
    "@有哪些笔画",
    "@能组成哪些常见词",
    "@的甲骨文形体",
    "@的字典注音",
    "@的本义是怎样来的",
    "@在古文中指什么",
    "@的笔画总共多少",
    "@为何这样写",
    "@的右半部分有什么含义",
    "@是不是象形字",
    "@古时读什么音",
    "@最早怎样写",
    "@有哪些异体",
    "@作姓氏怎样念",
    "@能用哪些词举例",
    "@是什么字形结构",
    "@的繁简两种写法",
    "@用字典怎么查",
    "@是什么意思呀",
    "@的笔顺能画出来吗",
    "@下面这个部件是什么",
    "@字翻译成英文是什么",
    "@字的意思解释一下",
    "@字的小篆图片",
    "@字是由哪些部分组成",
    "@字为何有那么多读音",
    "@的形旁在哪里",
    "@旁边能添什么部首",
    "@是不是多音字",
    "@在古汉语里表示什么",
    "@字的形声关系",
    "@后来是如何简化的",
    "@怎么用拼音写出来",
    "@的书写演变图",
    "@多少划",
    "@怎么造一个词",
    "@打一串常用词",
    "@字五行属性",
    "@在方言里怎么说",
    "@的词义发生过什么变化",
    "@字的流变",
    "@字最早出现在何时",
    "@字的偏旁叫什么",
    "@字在不同年代有哪些写法",
    "@字可以当量词吗",
    "@在文言文里是什么词性",
    "@比古时候简化了哪些地方",
    "@这个字的古音",
    "@这个字是怎么造出来的",
    "@這個字有何來歷",
    "@最初的字形",
    "@這個字的反切是甚麼",
    "@應該怎樣發音",
    "@是幾畫",
    "@對應的簡化字",
    "@有哪些寫法",
    "@的異體字",
    "@有沒有甲骨文",
    "@在古代是什麼意思",
    "@字的結構怎麼分析",
    "@這個偏旁是甚麼部件",
    "@的正體怎麼寫",
)
WITHIN = (
    "字典里面@字读什么",
    "请问@这个字出自哪里",
    "老师讲的@是哪一个部首",
    "说说@字是怎么产生的",
    "解释一下@字有什么意思",
    "可不可以拆开@给我看",
    "研究@字的源流",
    "书里的@字怎样念",
    "有没有@的手写体示例",
    "想找一下@的笔顺",
    "帮我查@怎么发音",
    "查下@字的古意",
    "小孩问我@这是什么字",
    "谁知道@怎么拼",
    "问@字怎样分解",
    "汉字@怎么念啊",
    "繁体的@要写几画",
    "我想学写@",
    "讲一讲@的来历好吗",
    "古人怎么表示@",
    "在古书里如何写@",
    "要查的字是@",
    "这个字我不懂：@",
    "字形查询 @",
    "古字图：@",
    "哪种篆书是@的古字形",
    "一直弄不清楚@的本义",
    "查一下怎么写这个字@",
    "看一下这个字吧@",
    "帮我看看@字古代是如何写成的",
    "古文中有@这个字吗",
    "给我查下字典中关于@的解释",
    "讲讲@在甲骨文之前的用法",
    "请用笔画出@的古文字",
    "能告訴我@的字義嗎",
    "說一下@的部首和筆劃",
    "想看@這個字的寫法",
    "講解@是哪種字",
    "查一下這個字的歷史：@",
    "為什麼@會是這個意思",
    "如何拆解@字",
    "一直想學@這個字",
)
EMBEDDED = (
    "What are the elements in @?",
    "When was @ first written?",
    "How did the meaning of @ change?",
    "Which part of @ gives its sound?",
    "What components form @?",
    "Why was @ invented?",
    "Is there more than one way to say @?",
    "Where is the phonetic element of @?",
    "Can you identify the radical inside @?",
    "How did the scribes end up drawing @ that way?",
    "What did @ use to mean?",
    "Does the sign @ represent an object?",
    "When does @ stand for a number?",
    "What image does @ suggest?",
    "Why does @ have this spelling?",
    "How can I learn to draw @?",
    "What does the form of @ depict?",
    "@ in the earliest dictionary",
    "Where does the Chinese character @ come from?",
    "Oldest attested form of @",
    "Modern reading of @ in Mandarin",
    "Old seal form for @",
    "History behind the shape @",
    "Chinese pictogram @",
    "How do we analyse @?",
    "@ and its ancestors",
    "The upper half of @",
    "Traditional meaning of @",
    "@ as a semantic indicator",
    "Could @ be an ancient pictograph?",
    "Reading the ideograph @",
    "Is @ derived from a drawing?",
    "Alternative pronunciation for @",
    "Derivation of Chinese @",
)
ZH_HEAD = (
    "",
    "有点好奇，",
    "在教孩子识字，",
    "想请教一下：",
    "看书时碰到一个问题，",
    "我有一个请求。",
    "幫個忙，",
    "查字，",
    "想问问，",
    "再问一句，",
    "读古文的时候，",
)
ZH_LEFT = (
    "从早到晚，",
    "按时间倒序，",
    "从后往前，",
    "由近代向前，",
    "依年代先后，",
    "由古至今，",
    "按照时间轴，",
    "以现代为起点，",
    "从旧到新，",
    "依照相反的順序，",
    "先寫後世的版本，",
    "按时代排列，",
    "按朝代，",
    "从古代起，",
    "从最近到古代，",
)
ZH_MID = (
    "帮忙列出",
    "展示一下",
    "說說",
    "给我画一画",
    "请举例说明",
    "我想看",
    "試著呈現",
    "给我看",
    "请解释",
    "说明一下",
    "排一下",
    "写出",
)
ZH_TAIL = (
    "@的各代书写形式",
    "@的歷代形體",
    "@字的前身",
    "@的早期写法",
    "@字怎么演变至今",
    "@的源流",
    "@的演变路径",
    "@如何从图画变成文字",
    "@字歷史上的寫法",
    "@的几种字形",
    "@的造字过程",
    "@的历史形态",
)
EN_HEAD = (
    "",
    "My teacher asks this. ",
    "One more thing. ",
    "I read this on a plaque. ",
    "In a museum guide I found the following question. ",
    "A student asked, ",
    "Please help. ",
    "Here's an example. ",
    "I don't know. ",
    "In old dictionaries, ",
)

BOTH = (
    ("I have @ and #.", "Please draw the {cue} one."),
    ("Entries in order, @, #.", "Find the {cue} character."),
    ("Given the two, @ and #,", "deal with the {cue} one."),
    ("I saw @ as well as #.", "Trace the {cue} mark for me."),
    ("Here are the two symbols. @, #.", "How is the {cue} one read?"),
    ("In this book we read @ and #.", "Please select the {cue} character."),
    ("Choose between @ and #.", "Read the {cue} item."),
    ("I took notes on two forms, @ and #.", "My question is about the {cue} one."),
    ("Letter A labels @ and letter B labels #.", "I need the {cue} example."),
    ("The two readings are @ and #.", "Bring me the {cue} figure."),
    ("One card says @ and the other says #.", "Tell me about the {cue} card."),
    ("In front of me I have @ and #.", "Where did the {cue} one come from?"),
    ("Look at @ and #.", "How did the {cue} one change?"),
    ("There are two, @ plus #.", "Show me the {cue} one alone."),
)
PAIR_ZH = (
    ("请看@和#，", "画出{cue}的字形。"),
    ("依次是@、#，", "解释一下{cue}。"),
    ("看見了@跟#，", "想知道{cue}的故事。"),
    ("我写了@，然后写了#。", "帮我查查{cue}的来历。"),
    ("有一對字，@與#。", "請畫{cue}。"),
    ("两个字为@和#。", "讲讲{cue}怎么读。"),
    ("今天查阅@和#这对汉字，", "只需展示{cue}。"),
    ("两个选项是@和#。", "问的是{cue}的篆书。"),
    ("看到@以及#，", "能说说{cue}的本义吗？"),
    ("纸上印了两个字：@，#。", "我只想了解{cue}。"),
    ("把@和#写在一起，", "{cue}是怎樣來的？"),
    ("今天写的是@、#，", "列出{cue}的读法。"),
    ("这两处是@及#。", "我指的是{cue}。"),
    ("字例有@和#。", "找{cue}的歷史。"),
)
EN_CUE = (
    ("first", "second"),
    ("former", "latter"),
    ("left", "right"),
    ("first", "last"),
    ("left-hand", "right-hand"),
)
ZH_CUE = (
    ("第一个字", "第二个字"),
    ("前者", "后者"),
    ("前一个", "后一个"),
    ("第一個", "第二個"),
    ("前者", "後者"),
    ("左邊那個", "右邊那個"),
    ("左边", "右边"),
    ("左边那个字", "右边那个字"),
    ("第一字", "第二字"),
    ("第一项", "第二项"),
    ("第1字", "第2字"),
    ("第1个", "第2个"),
    ("前面一个", "后面一个"),
)
TWO_EN = (
    ("Number one is @, number two is #. Draw number {}.", "one", "two"),
    ("1 = @. 2 = #. Return {} only.", "1", "2"),
    ("Show me example {} out of @ and #.", "1", "2"),
    ("Draw the {} character from the pair @ and #.", "first", "second"),
    ("I need the {} out of these two Chinese marks, @ and #.", "former", "latter"),
    ("Which forms do you have for the {} entry among @ and #?", "left", "right"),
    ("I listed @ as A, # as B. Draw {}.", "A", "B"),
    ("A. @. B. #. Give the history of {}.", "A", "B"),
    ("One is @, two is #. Select the {} entry.", "first", "second"),
    ("I see @. Then I see #. What is the old form of the {}?", "former", "latter"),
    ("Look at the {} of these two glyphs, @ next to #.", "left", "right"),
    ("I have @ and #. Skip the {} one and draw the other.", "second", "first"),
    ("How do you spell the sign on the {} here, @ #?", "left", "right"),
    (
        "The one on the left is @. The other is #. Tell me about the {} one.",
        "left",
        "right",
    ),
    (
        "I saw @ at the top and # at the bottom. Trace the one at the {}.",
        "top",
        "bottom",
    ),
)
TWO_ZH = (
    ("甲：@，乙：#。查{}。", "甲", "乙"),
    ("左是@，右是#。我問{}邊的。", "左", "右"),
    ("第一个是@，第二个是#。写第{}个。", "一", "二"),
    ("按次序记下@和#，请讲第{}个。", "1", "2"),
    ("两张卡片分别写@和#。我要第{}张上的字。", "一", "二"),
    ("我看到@和#，请忽略第{}个，查另一个。", "二", "一"),
    ("有@和#兩個字。請讀第{}個字。", "一", "二"),
    ("字例@、#。查第{}字的起源。", "一", "二"),
    ("请说一下{}的构造，候选字是@和#。", "前者", "后者"),
    ("请比较后画出第{}个，字是@和#。", "一", "二"),
    ("只需要{}例的古字：@、#。", "首", "末"),
    ("我对{}边这个字有疑问，两个字分别是@和#。", "左", "右"),
    ("查{}一字的来历：@和#。", "前", "后"),
    ("帮我读第{}个：@、#。", "1", "2"),
    ("说一说第{}处，依次是@和#。", "一", "二"),
    ("給我看第{}字，先是@再是#。", "一", "二"),
    ("例1是@，例2是#，把例{}用楷书写出来。", "1", "2"),
    ("上面写@，下面写#，请帮我看看{}面那个。", "上", "下"),
)
FOCUS = (
    (
        "@ is the word I'm asking about. # is there for comparison.",
        "@ is there for comparison. # is the word I'm asking about.",
    ),
    ("Can you draw @? Ignore #.", "Ignore @. Can you draw #?"),
    ("Tell me about @, leaving # out.", "Leave @ out and tell me about #."),
    ("Trace @ as used in #.", "Use @ to explain the history of #."),
    (
        "@ is new to me. I already know #. Explain the new one.",
        "I already know @. # is new to me. Explain the new one.",
    ),
)
FOCUS_ZH = (
    ("我想看@的演变，不用讲#。", "不用讲@，我想看#的演变。"),
    ("请写@，跳过#。", "跳过@，请写#。"),
    ("我要查@，#只是例子。", "@只是例子，要查的是#。"),
    ("画出@的篆书，旁边的#不用管。", "旁边的@不用管，画出#的篆书。"),
    (
        "我不會寫@，已經學會#。教我不會的那個。",
        "我已经学会@，不会写#。教我不会的那个。",
    ),
)


def quote(frame, quotes):
    left, right = quotes
    return frame.replace("@", left + "@" + right).replace("#", left + "#" + right)


@lru_cache(maxsize=2)
def singles(lang):
    if lang == "en":
        easy = EMBEDDED
        ext = tuple(a + b for a, b in product(EN_HEAD, EMBEDDED))
    else:
        easy = PLAIN + WITHIN
        ext = tuple(a + b + "。" for a, b in product(ZH_HEAD, PLAIN + WITHIN))
        ext += tuple(a + b + t + "。" for a, b, t in product(ZH_LEFT, ZH_MID, ZH_TAIL))
    old = sentence_frames.pools(lang)
    return (easy, easy, ext, ext, *old)


@lru_cache(maxsize=2)
def doubles(lang):
    en = lang == "en"
    basic = tuple(
        tuple(a + (" " if en else "") + b.format(cue=k) for k in cue)
        for (a, b), cue in product(BOTH if en else PAIR_ZH, EN_CUE if en else ZH_CUE)
    )
    special = tuple(
        (base.format(left), base.format(right))
        for base, left, right in (TWO_EN if en else TWO_ZH)
    )
    focus = FOCUS if en else FOCUS_ZH
    return (basic, basic, basic, special, special, focus)


def lesson(lang, two, rng):
    if lang not in ("en", "zh"):
        raise ValueError(lang)
    quotes = rng.choice(
        [("", "")] * 6 + [("“", "”"), ("‘", "’"), ("「", "」"), ("『", "』")]
    )
    if not two:
        return [quote(rng.choice(rng.choice(singles(lang))), quotes)]
    lead = (
        rng.choice(EN_HEAD if lang == "en" else ZH_HEAD)
        if rng.randrange(3) == 0
        else ""
    )
    return [
        lead + quote(frame, quotes) for frame in rng.choice(rng.choice(doubles(lang)))
    ]
