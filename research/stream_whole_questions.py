"""A separate written panel for visual selection. No inference imports."""

from hashlib import sha256

BY_STYLE = {
    "甲骨文": (
        (
            "这一个字在甲骨上是怎么刻的，能把字形挑出来吗？",
            "单独发来那张甲骨文的图吧。",
            "我想看拓片里甲骨文这个阶段。",
            "给小朋友看看刻在龟甲上的文字。",
        ),
        (
            "Which drawing shows how it looked on oracle bones?",
            "Crop the sample of oracle-bone writing for a slide.",
            "Is there an example in oracle bone script here? Let me see it.",
            "Show only the character incised on the oracle bone.",
        ),
    ),
    "金文": (
        (
            "我要临摹金文，能把图里的那个字裁给我吗？",
            "只要对应铜器铭文的图。",
            "青铜器上那种写法给我一份。",
            "从这几种里面挑一下金文呗。",
        ),
        (
            "I'd like to copy the bronze inscription.",
            "Give me just the drawing labeled bronze script, if printed.",
            "Which picture goes with bronze writing?",
            "Send a clipping of the character as it appears on bronzes.",
        ),
    ),
    "小篆": (
        (
            "能把小篆这一格贴到回答里吗？",
            "嗯，我只看小篆。",
            "有秦朝的小篆字形吗，发图就行。",
            "我要看看小篆体的字。",
        ),
        (
            "Paste just the small seal script in your reply.",
            "Pick out the example in Qin small seal.",
            "Is there a lesser seal form I can copy?",
            "I only want the small-seal drawing, thanks.",
        ),
    ),
    "隶书": (
        (
            "我练汉隶，帮我切出隶书字样。",
            "这里隶书跟我学的一样吗，发我原字。",
            "只想看一眼隶体。",
            "你帮我把其中的隸書找出來吧。",
        ),
        (
            "Get me an image of the clerical form.",
            "Show how this one is written in clerical script.",
            "Clip out its clerical hand for my flashcard.",
            "Any clerical writing among these? Return that picture.",
        ),
    ),
    "楷书": (
        (
            "帮忙裁一份正楷的图。",
            "我想拿楷书那一个做样本。",
            "能发幅书上楷体的例图吗？",
            "單選楷書那個。",
        ),
        (
            "Do you have the regular script version on this page?",
            "Put the drawing in standard script here.",
            "I'd like to trace the regular hand.",
            "Pick the form under the label for regular writing.",
        ),
    ),
    "简化字": (
        (
            "我只用简化字，麻烦发一下。",
            "它简化后是怎么写的？把图给我。",
            "请单拿简体字那一个。",
            "看看書裏的簡化字。",
        ),
        (
            "Which is the simplified character? I need its picture.",
            "Extract only the simplified Chinese version.",
            "Do they show a simplified spelling? Please copy the figure.",
            "Send me the sample after simplification.",
        ),
    ),
    "行书": (
        (
            "如果有行书字样就发我。",
            "给我看行书的那幅。",
            "我准备写行书，能裁个字帖吗？",
            "请帮忙把行書单独放出来。",
        ),
        (
            "I'd like a cutting in running script.",
            "Take the picture in semi-cursive script for my notebook.",
            "Can you find the running hand among those forms?",
            "Use the running script example as the whole answer.",
        ),
    ),
    "草书": (
        (
            "我喜欢草书，只给一幅这个吧。",
            "裁一下你能找到的草书。",
            "要写草体，给我看例字。",
            "想看看草書的樣子。",
        ),
        (
            "Pick out the cursive style this time.",
            "Send what's printed in cursive script.",
            "Can I see one sample of this character in the cursive hand?",
            "Looking for its cursive form. Just the image.",
        ),
    ),
}
FULL = (
    (
        "把这些字形从最上面到最下面一字不漏地给我。",
        "请保留出版时的顺序给我全部字形。",
        "这一栏整个演变的图我都需要。",
        "想看历代写法，依原样排列就行。",
        "我对这个字的演化很好奇，能贴出每一个时期的例字吗？",
        "该页把字排了一列，我想逐个看看。",
        "都发来吧，别漏掉任何一种字体。",
        "请依次贴出该字在书中列出的所有形态。",
    ),
    (
        "Send the complete history as a strip of pictures.",
        "Can I have every single drawing in the order printed?",
        "Copy this column in full for me.",
        "Show me how this character evolved through all stages.",
        "Give me the entire set in page order.",
        "Keep each version of the character, top to bottom.",
        "I want the full range of scripts shown here.",
        "Every pictured form please, left in its original sequence.",
    ),
)
PAIR = (
    (
        ("金文", "小篆"),
        "并排放两个，左边金文右边小篆。",
        "Put small seal script first and the bronze inscription second.",
    ),
    (
        ("楷书", "隶书"),
        "先发楷书，再附个隶书供对比。",
        "Set the clerical example beside the regular one, in that order.",
    ),
    (
        ("隶书", "甲骨文"),
        "请按隶书、甲骨文的先后发两张图。",
        "Could you crop the oracle bone and then the clerical script?",
    ),
    (
        ("小篆", "简化字"),
        "我想看看小篆变成简化字的两张图。",
        "The simplified character, then its small seal form.",
    ),
    (
        ("草书", "行书"),
        "草书在前，行书随后，这样我好对照。",
        "I'll need running script and cursive hand as two separate drawings.",
    ),
    (
        ("甲骨文", "甲骨文"),
        "我想做左右对照，甲骨文、甲骨文，各放一遍。",
        "Show oracle bone, then oracle bone again.",
    ),
    (
        ("行书", "楷书"),
        "我想要行书跟楷书那两格，照我说的顺序来。",
        "Clip the regular form and follow it with the running hand.",
    ),
    (
        ("金文", "金文"),
        "先给金文，再来一次金文。",
        "Give me the bronze lettering and repeat the same bronze lettering.",
    ),
)
TRIPLE = (
    (
        ("甲骨文", "金文", "小篆"),
        "能按甲骨文、金文和小篆的顺序截三幅图吗？",
        "I'd like small seal first, then bronze script, then oracle bones.",
    ),
    (
        ("隶书", "小篆", "隶书"),
        "隶书在两边，小篆在中间。",
        "Print clerical script, small seal script and clerical script again.",
    ),
    (
        ("行书", "草书", "楷书"),
        "我得练行书，然后是草书，最后楷书。给例字好吗？",
        "First regular, next cursive, then running script. Pictures only.",
    ),
    (
        ("简化字", "小篆", "金文"),
        "给我简化字、小篆、金文，按这个逆序来。",
        "Select the bronze, small seal and simplified forms in order.",
    ),
    (
        ("楷书", "金文", "楷书"),
        "一行放楷书、金文、楷书三个图。",
        "I need regular script, bronze script and regular script once more.",
    ),
    (
        ("甲骨文", "隶书", "行书"),
        "截取甲骨文跟隶书，还有行书。",
        "Start with the running form, then clerical and finally oracle bone.",
    ),
    (
        ("金文", "隶书", "小篆"),
        "金文和隶书放前面，接着补一幅小篆。",
        "Take small seal, clerical hand and bronze inscriptions for my notes.",
    ),
    (
        ("草书", "行书", "草书"),
        "依次给我草书、行书、草书。",
        "Can you show cursive, running script, then cursive again?",
    ),
)


def requests(page):
    if isinstance(page, bool) or not isinstance(page, int) or page < 0:
        raise ValueError("Page ordinal required")
    out = []

    def add(kind, j, t, wanted):
        out.append(
            dict(
                prompt=sha256(t.encode()).hexdigest(),
                question=t,
                language=("zh", "en")[j],
                kind=kind,
                labels=list(wanted) if wanted else None,
            )
        )

    for i, (key, versions) in enumerate(BY_STYLE.items()):
        for j, items in enumerate(versions):
            add("single", j, items[(page + 3 * i + j) % len(items)], (key,))
    for offset, (kind, names) in enumerate((("pair", PAIR), ("triple", TRIPLE))):
        keys, a, b = names[(page + 3 * offset) % len(names)]
        add(kind, 0, a, keys)
        add(kind, 1, b, keys[::-1])
    for j, items in enumerate(FULL):
        for offset in (0, len(items) // 2):
            add("column", j, items[(page + offset) % len(items)], None)
    assert len(out) == len(set(y["prompt"] for y in out)) == 24
    return out


def targets(q, titles):
    if q["labels"] is None:
        return tuple(range(len(titles)))
    return tuple(titles.index(s) for s in q["labels"] if s in titles)
