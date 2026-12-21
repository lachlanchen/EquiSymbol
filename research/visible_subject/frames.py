"""Source of variable subjects. @ is replaced before rendering. No coordinates supplied."""

import itertools

EN = (
    (
        "",
        "For a friend, ",
        "On this page, ",
        "For our poster, ",
        "At school, ",
        "For my notes, ",
    ),
    (
        "I want to see",
        "I'd love a drawing of",
        "can you illustrate",
        "could you show",
        "I need images of",
        "let me see",
        "we need to compare",
    ),
    (
        "the character @",
        "@",
        "how @ has been written",
        "the forms of @",
        "the evolution of @",
        "the different ways to write @",
        "how the symbol @ changed",
        "the original @ and its variants",
    ),
    (
        ".",
        " over time.",
        " in the examples?",
        " using the original shapes?",
        " in order of appearance.",
        " in a list please.",
        " as shown in the dictionary.",
        ", oldest first.",
        ", newest first.",
    ),
)
ZH = (
    (
        "",
        "如果方便，",
        "老师，",
        "今天",
        "麻烦你，",
        "请问，",
        "为了解释给孩子听，",
        "在展览里，",
    ),
    (
        "请列一下",
        "可以给我找一下",
        "能不能给我看一下",
        "我特别想了解",
        "让我比较一下",
        "我们需要几张图，看看",
        "有没有",
        "我得查一查",
    ),
    ("@字", "这个@字", "@这个汉字", "「@」", "汉字@", "“@”", "@", "古文字@"),
    (
        "的图",
        "的变化",
        "的原貌",
        "的几种写法",
        "的历史图例",
        "的原始字形",
        "的书写过程",
        "的演变",
        "是怎么写的",
    ),
    (
        "？",
        "。",
        "，有图最好。",
        "，请先看较早的。",
        "，请先看较晚的。",
        "，按时代排一排吧。",
        "，我想看看全部。",
        "，按顺序列出。",
    ),
)
INTRO = {
    "en": (
        (
            "Can you follow @ through the different scripts?",
            "Please compare @ in the illustrated dictionary.",
            "What happened to @ over the centuries?",
            "When did @ take on its present appearance?",
            "Here is the character @.",
            "I have been studying @.",
            "Let's trace @ together.",
            "@ is a character I saw yesterday.",
            "The professor mentioned @.",
            "That sign looks like @.",
            "What's the story behind @?",
            "For my report on @ I need some help.",
            "I don't know much about @.",
        ),
        (
            "",
            " Show me only the glyphs.",
            " Start in the past.",
            " I'd like the latest stage first.",
            " Go from the last picture to the first.",
            " Go from the first picture to the last.",
            " Could you include the historical forms?",
            " Put the pictures in a single line.",
            " I need all the entries in the book.",
        ),
    ),
    "zh": (
        (
            "古代人是怎样书写@的？",
            "我在图书馆看到一个@字。",
            "你会写@吗？",
            "请帮忙查一下@。",
            "我有点看不懂@。",
            "能解释一下@的历史吗？",
            "@字是怎么来的呢？",
            "书上的@有几种形态？",
            "@在各时期都一样吗？",
            "我问的是“@”。",
            "能找一下古代的@吗？",
            "有人提到@这个字。",
            "能看看@字吗？",
            "先说说@吧。",
            "怎么写@，你知道吗？",
            "我对这个@字的来历很好奇。",
            "@有什么故事？",
        ),
        (
            "",
            "给我按先后顺序排好。",
            "先看现代，再看古代。",
            "先看古代，再看现代。",
            "我想按顺序看变化。",
            "你能用图说明吗？",
            "要看字形，不是读音。",
            "请显示各时期的图。",
            "把最早的留在后面。",
            "把最晚的留在后面。",
            "能否按年份倒排？",
            "把它的早期写法放在前头。",
        ),
    ),
}


def pools(lang):
    data = []
    for parts in ((EN if lang == "en" else ZH), INTRO[lang]):
        result = []
        for v in itertools.product(*parts):
            text = "".join(v)
            if lang == "en":
                text = text[0].upper() + text[1:]
            assert text.count("@") == 1
            result.append(text)
        data.append(result)
    return data
