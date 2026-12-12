"""Fixed evaluation wording, deliberately separate from model and training code.

The requested terms are the literal labels in the books. These prompts
cannot establish the chronology or correctness of the underlying editions.
"""

from hashlib import sha256

SINGLE = {
    "甲骨文": (
        (
            "这页里，甲骨文的那种写法是哪个？",
            "我正在看早期文字，想把甲骨文那幅单独留下。",
            "请从扫描页把甲骨文找给我看。",
            "只想看甲骨上的字形，书里如果有就给我。",
        ),
        (
            "Which of these drawings is the oracle bone form?",
            "I am making notes. Can I get the form on oracle bones?",
            "Is there an oracle-bone inscription here? Just the glyph, please.",
            "From this page I only need the oracle bone illustration.",
        ),
    ),
    "金文": (
        (
            "书里金文那一栏怎么写这个字？",
            "麻烦把这里的金文单独摘出来。",
            "我找的是青铜器铭文里的写法。",
            "如果能见到金文的话，给我那张图吧。",
        ),
        (
            "I am interested in the bronze inscription on this sheet.",
            "Could you pull out the bronze form on this page?",
            "Which one would I see on bronzes?",
            "Cut out the example of bronze script for my notes.",
        ),
    ),
    "小篆": (
        (
            "这页的小篆在哪儿？光给图就好。",
            "它如果用小篆来写，会是图中的哪一个？",
            "帮我取下书里小篆的字样。",
            "我想知道小篆写出来的样子。",
        ),
        (
            "Can I see the small seal inscription by itself?",
            "How does this character look in small-seal script?",
            "Please clip out the small seal version printed on the page.",
            "I am comparing seal styles. Which is the lesser seal example?",
        ),
    ),
    "隶书": (
        (
            "隶书的样子能让我看一下吗？",
            "我准备学隶书，请把这页的例字发我。",
            "给我的临帖本留一张这里的隶书。",
            "那张隸書的图是哪张？",
        ),
        (
            "What would the clerical form look like?",
            "Could you isolate just the clerical script sample for me?",
            "I need this page's clerical example for practice.",
            "For the exhibit, please pick the one in clerical hand.",
        ),
    ),
    "楷书": (
        (
            "这里面哪一个是楷书的范例呀？",
            "只抄楷体的字，不用介绍。",
            "我想练练这个字的楷书。",
            "按图上给的，楷書怎么写？",
        ),
        (
            "Which illustration is the one in regular script?",
            "What does the standard script exemplar look like here?",
            "Send the regular hand sample on its own.",
            "Please pick out the regular script rendition for me.",
        ),
    ),
    "草书": (
        (
            "请帮我从图中认出草书。",
            "想知道这一个字的草体是什么样。",
            "书里的草書能不能截给我？",
            "这几个写法中请单独展示草书字样。",
        ),
        (
            "Show just the cursive specimen from the right column.",
            "Which of the signs corresponds to cursive writing?",
            "I am after the cursive hand, can you copy it?",
            "Just the example in cursive would be great.",
        ),
    ),
    "行书": (
        (
            "图里标成行书的字样我想存一下。",
            "我只想临摹行書那个版本。",
            "能把行书的那个字单列给我吗？",
            "行书写法看上去是什么样的呢？",
        ),
        (
            "What is the shape in running script?",
            "For comparison I'd like the running hand on the page.",
            "Select the sample of running script, please.",
            "Can you extract its semi-cursive form?",
        ),
    ),
    "简化字": (
        (
            "图中有专门列简化字吗？有就截出来。",
            "我只要写明是简化字的那一个。",
            "可以给我看单列的简体字吗？",
            "能找到下边标的簡化字吗？",
        ),
        (
            "Is a simplified form shown separately? If yes, show it.",
            "Please give me the drawing marked as simplified.",
            "Do you see an explicit simplified character entry here?",
            "Which of these examples is labelled simplified?",
        ),
    ),
}
PAIRS = (
    (
        "隶书",
        "小篆",
        "两张图就够了。隶书在前，小篆在后。",
        "Small seal first and clerical second, please.",
    ),
    (
        "行书",
        "楷书",
        "先让我看行书，再给我楷书的样子。",
        "I'd like regular script followed by running script.",
    ),
    ("草书", "隶书", "请按顺序截出草书及隶书。", "In order, take the clerical and cursive forms."),
    (
        "楷书",
        "草书",
        "把这个字的楷书和草书放一起，顺序照我说的。",
        "Could I have the cursive form and then the regular one?",
    ),
    (
        "小篆",
        "行书",
        "小篆跟行书，各取一张给我。",
        "Please paste the running script sample before the small seal form.",
    ),
    ("草书", "小篆", "先截草体，然后小篆。", "Compare in this order, small seal and cursive."),
    (
        "行书",
        "隶书",
        "需要两种字样，行书、隶书。",
        "I want two illustrations, clerical followed by running script.",
    ),
    (
        "小篆",
        "楷书",
        "给我看一下小篆，后面接楷书。",
        "Put regular script first, with the small seal example afterwards.",
    ),
    (
        "隶书",
        "楷书",
        "我想对比隶书与楷书，前者排前面。",
        "Can you place the regular form first and the clerical form next?",
    ),
    (
        "行书",
        "草书",
        "请将行书和草书的原图依次排开。",
        "Give me the cursive sample followed by the running hand.",
    ),
)
ENTIRE = (
    (
        "图里的字形全部按原顺序给我。",
        "把这一列所有的例字依次摘出来。",
        "想看这里列出的完整演变过程，请直接给图。",
    ),
    (
        "Can I have the whole column of drawings in order?",
        "I want to see every shape in the original order.",
        "Could I see the complete sequence of forms on this page?",
    ),
)


def questions(ordinal):
    if not isinstance(ordinal, int) or isinstance(ordinal, bool) or ordinal < 0:
        raise ValueError("Invalid index")
    out = []

    def add(language, kind, prompt, targets):
        out.append(
            dict(
                question=prompt,
                kind=kind,
                language=language,
                labels=targets,
                prompt=sha256(prompt.encode()).hexdigest(),
            )
        )

    for i, (label, items) in enumerate(SINGLE.items()):
        for j, lang in enumerate(("zh", "en")):
            add(lang, "single", items[j][(ordinal + 3 * i + j) % len(items[j])], [label])
    a, b, zh, en = PAIRS[ordinal % len(PAIRS)]
    add("zh", "two", zh, [a, b])
    add("en", "two", en, [b, a])
    for j, lang in enumerate(("zh", "en")):
        add(lang, "all", ENTIRE[j][(ordinal + j) % len(ENTIRE[j])], None)
    assert len(out) == 20
    return out
