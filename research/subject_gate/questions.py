"""A separate set of authored requests. Production sees only the printed marks."""

from collections import Counter

DIRECT = {
    "en": (
        "I've seen △ in a text. Could you bring up its older forms, side by side?",
        "Could you trace the shape of △ for me from the earliest form in your book?",
        "I'm interested in where △ comes from. Please bring up the drawings in order.",
        "What forms of △ are recorded in this collection?",
        "Is there a sequence of early forms under △? I'd like to see that sequence.",
        "I'm making a card for △. Could you find the original illustrations?",
        "I'm looking for the old pictures of △, from the first to the last.",
        "What would I see in the margin if I opened the entry for △?",
        "I need an illustration of the way △ has been written over the centuries.",
        "I'd love to see △ as it was written before the modern script.",
        "This is for my notes on △. What do the old drawings look like?",
        "Please find △ for me and keep the illustrations in the original order.",
    ),
    "zh": (
        "我刚读到△这个字，想看看它原来的形状，能帮我翻一下书吗？",
        "查一下△的来历吧，我想看看每一步的字形。",
        "想从最早的写法开始看△的变化，能给我书里的图吗？",
        "能把收在△字下面的那些古文字都给我看看吗？",
        "能不能看看△在不同年代的写法到底差在哪里？",
        "要是想教人认△，书里有没有一组图可以参考？",
        "我对△的字源感兴趣，想按顺序看看每种写法。",
        "能不能把书里讲△的那一栏图单独拿出来？",
        "给我找一下△最初的样子，还有后来几次变化的图。",
        "我打算把△的古代写法临摹一遍，书里是怎么画的？",
        "你能从这本书里找出△以前的样子吗？最好按原来的次序。",
        "我想做一张△字的卡片，需要书上那一列图片。",
    ),
}
TWIN = {
    "en": (
        ("For my notes, {} △ and {} □.", "copy", "skip"),
        ("This time {} △, {} □.", "show me", "leave out"),
        ("{} the forms of △. {} the forms of □.", "Keep", "Omit"),
        ("In the margin, {} △ and {} □.", "include", "exclude"),
        ("From this book {} △. Please {} □.", "get", "ignore"),
        ("{} the drawings of △ and {} those of □.", "Bring up", "Set aside"),
        ("For now, {} the entry for △ and {} the entry for □.", "pick", "pass over"),
        ("Of the two, {} △ and {} □.", "return", "discard"),
        ("{} △ for me. {} □ for me.", "Draw", "Skip"),
        ("We should {} △ but {} □.", "keep", "drop"),
        ("Along the side, {} △ then {} □.", "show", "omit"),
        ("Here is my request. {} △. {} □.", "Display", "Ignore"),
    ),
    "zh": (
        ("抄书上的图，{}△，{}□。", "请抄", "不抄"),
        ("今天先{}△，{}□。", "看", "跳过"),
        ("{}△的字形，{}□的字形。", "请给出", "先忽略"),
        ("麻烦你{}△，{}□。", "给我", "不要给我"),
        ("查字源时{}△，{}□。", "列出", "略去"),
        ("{}△字的图，{}□字的图。", "保留", "去掉"),
        ("这一次只问字形，{}△、{}□。", "选", "不选"),
        ("看书中的图。{}△，{}□。", "我要看", "不需要看"),
        ("我在选图，{}△那列，{}□那列。", "留下", "省略"),
        ("{}△的演变，{}□的演变。", "给我看", "别给我看"),
        ("找两栏中的一栏。{}△，{}□。", "展示", "略过"),
        ("我要临摹。{}△，{}□。", "请发来", "不要发"),
    ),
}


def prompts(rows, books):
    for book in books:
        chosen = [r for r in rows if r["book"] == book and r["eligible"]]
        assert len({r["head"] for r in chosen}) == len(chosen)

        def add(target, query, lang, kind, j):
            for camera in (False, True):
                yield dict(
                    edition=book,
                    pair=j,
                    kind=kind,
                    language=lang,
                    target=target["ordinal"],
                    text=query,
                    print="camera" if camera else "standard",
                    damage=(j % 26 + 1) if camera else 0,
                )

        for i, r in enumerate(chosen):
            yield from add(r, r["head"], "glyph", "direct", i // 2)
        for j, (first, second) in enumerate(zip(chosen[::2], chosen[1::2])):
            for lang in ("zh", "en"):
                frame = DIRECT[lang][j]
                both, yes, no = TWIN[lang][j]
                twins = [
                    both.format(*pair)
                    .replace("△", first["head"])
                    .replace("□", second["head"])
                    for pair in ((yes, no), (no, yes))
                ]
                assert twins[0] != twins[1] and Counter(twins[0]) == Counter(twins[1])
                for target, twin in zip((first, second), twins, strict=True):
                    yield from add(
                        target, frame.replace("△", target["head"]), lang, "direct", j
                    )
                    yield from add(target, twin, lang, "pair", j)
