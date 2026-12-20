"""Question and supervision bank. Never imported by the reader."""

from hashlib import sha256

from equisymbol.visual_dialogue.volume import STAGES

FIELDS = {
    "sign": (
        *STAGES,
        "definition",
        "original meaning",
        "glyph origin",
        "analysis",
        "formation",
        "說文",
        "經文",
    ),
    "word": (
        "entry",
        "origin",
        "ancestor",
        "source language",
        "source form",
        "language",
        "root form",
        "root",
        "root gloss",
        "parts",
        "base",
        "prefix",
        "suffix",
        "formation",
        "type",
        "meaning",
        "examples",
        "definition",
        "sense",
    ),
}
LABEL = {
    "oracle": ("Oracle bone", "甲骨文"),
    "bronze": ("Bronze", "金文"),
    "spring_autumn": ("Spring and Autumn", "春秋文字"),
    "warring_states": ("Warring States", "战国文字"),
    "seal": ("Seal script", "篆书"),
    "clerical": ("Clerical script", "隶书"),
    "definition": ("Definition", "释义"),
    "original meaning": ("Original meaning", "本义"),
    "glyph origin": ("Glyph origin", "字形来源"),
    "analysis": ("Analysis", "分析"),
    "formation": ("Formation", "构形"),
    "說文": ("Shuowen", "说文"),
    "經文": ("Entry text", "经文"),
    "entry": ("Entry", "词典条目"),
    "origin": ("Etymology", "词源"),
    "ancestor": ("Ancestor", "祖形"),
    "source language": ("Source language", "来源语言"),
    "source form": ("Source form", "来源形式"),
    "language": ("Language", "语言"),
    "root form": ("Root form", "词根原形"),
    "root": ("Root", "词根"),
    "root gloss": ("Root gloss", "词根释义"),
    "parts": ("Parts", "构词成分"),
    "base": ("Base", "词基"),
    "prefix": ("Prefix", "前缀"),
    "suffix": ("Suffix", "后缀"),
    "type": ("Type", "类别"),
    "meaning": ("Meaning", "含义"),
    "examples": ("Examples", "例词"),
    "sense": ("Sense", "义项"),
}


def label(pool, field, lang):
    if field not in FIELDS[pool] or lang not in ("en", "zh"):
        raise ValueError(field)
    if pool == "word" and field == "formation" and lang == "zh":
        return "构词法"
    return LABEL[field][lang == "zh"]


def rank(key):
    return sha256(("illustrated-guide/1200370/" + key).encode()).hexdigest()


def pick(key, n):
    return int(rank(key), 16) % n


def positions(pool, table):
    """First matching field on each physical row, in declared order."""
    names = FIELDS[pool]
    return sorted(
        (j for j, r in enumerate(table.rows) if r.field in names),
        key=lambda j: names.index(table.rows[j].field),
    )


TEACH = {
    "sign": {
        "en": (
            "How did the character {h} evolve and what does it mean?",
            "What is the story of the character {h}?",
            "Where does {h} come from? Show me its development.",
            "Trace the history of {h} and illustrate it.",
            "Tell me about the origin of the character {h}.",
        ),
        "zh": (
            "讲讲{h}字的来历和演变。",
            "{h}这个字是怎么来的？",
            "我想了解{h}的字形演变和含义。",
            "{h}字的历史",
            "说说{h}的由来，配上图。",
            "{h}字是怎么演变的？",
        ),
    },
    "word": {
        "en": (
            "Where does {h} come from?",
            "What is the origin of the word {h}?",
            "What is the etymology of {h}?",
            "Tell me about the history of {h}.",
            "Walk me through the origin of {h}.",
        ),
        "zh": (
            "说说{h}这个词的来历。",
            "{h}这个单词是怎么来的？",
            "想了解{h}的词源和构成。",
            "解释一下{h}的词源。",
            "{h}的来历",
        ),
    },
    "specific": {
        "en": (
            "Just show me the {f} for {h}.",
            "For {h}, give me the {f} only.",
            "Let me see the {f} of {h}.",
            "What is the {f} for {h}?",
        ),
        "zh": (
            "只给我看{h}的{f}。",
            "我只想要{h}的{f}。",
            "{h}的{f}是什么？",
            "请列出「{h}」的{f}。",
        ),
    },
    "intervention": {
        "en": (
            "Please name the item I give you.",
            "Which item did I pick?",
            "Identify the selection.",
        ),
        "zh": ("帮我标明我选的是什么。", "我挑了哪一项？", "请标注我给的这一项。"),
    },
}
TEST = {
    "sign": {
        "en": (
            "Can you show how {h} came to be written this way?",
            "What can you tell me about the history and meaning of {h}?",
            "I would like an illustrated history of {h}.",
            "How has the way people write {h} changed over time?",
            "Show how the character {h} developed. What does it stand for?",
        ),
        "zh": (
            "能用图说一下「{h}」是怎样一步步演变来的吗？",
            "我很好奇，古人怎么写{h}，又是什么意思？",
            "能给我看看{h}的源流吗？",
            "{h}字的演化过程是什么样的？",
            "{h}是怎么写成今天这样的？",
        ),
    },
    "word": {
        "en": (
            "Could you explain the roots and background of {h}?",
            "What's the story behind {h}?",
            "How did {h} get into English?",
            "How far back can we trace {h}?",
            "I was wondering where the word {h} came from.",
        ),
        "zh": (
            "能帮我看看{h}这个单词的身世吗？",
            "我想知道英语中的{h}是从哪儿来的。",
            "请讲解「{h}」的起源。",
            "可以帮我溯源一下{h}吗？",
            "追溯一下单词{h}的历史。",
        ),
    },
    "specific": {
        "en": (
            "I'm only interested in the {f} of {h}.",
            "Could you pull out just the {f} under {h}?",
            "Can I see the {f} for {h}, by itself?",
        ),
        "zh": (
            "关于「{h}」，只需{f}这一项。",
            "能帮我单独找出{h}的{f}吗？",
            "{h}这个条目，我只看{f}。",
        ),
    },
    "intervention": {
        "en": (
            "What would you call the item I marked?",
            "Give the name of my selection.",
        ),
        "zh": ("我指出的这一栏叫什么？", "我给你的属于哪一项？"),
    },
}


def ask(head, key, pool, task, field, lang, review):
    forms = (TEST if review else TEACH)[pool if task == "broad" else task][lang]
    f = label(pool, field, lang) if task == "specific" else ""
    return forms[pick(f"wording/{task}/{lang}/{key}", len(forms))].format(h=head, f=f)


def requested(key, seq):
    n = len(seq)
    if n < 2:
        raise ValueError("Need two rows")
    first = pick("shown/" + key, n)
    second = (first + 1 + pick("other/" + key, n - 1)) % n
    return seq[pick("request/" + key, n)], (seq[first], seq[second])
