"""Questions fixed before the new enrolment. @ occupies the subject role."""


def pairs(rows):
    choices = []
    for pattern, early, late in rows:
        assert pattern.count("@") == pattern.count("{}") == 1
        choices.append((pattern.format(early), pattern.format(late)))
    return tuple(choices)


EN = pairs(
    (
        (
            "My class is discussing @. Can I see the written forms with the {} one at the beginning?",
            "oldest",
            "newest",
        ),
        (
            "Is there a set of pictures of @ in the book? Arrange them from {}.",
            "past to present",
            "present to past",
        ),
        (
            "What were the recorded shapes of @? I'd like {} at the end.",
            "the most recent",
            "the most ancient",
        ),
        ("I'm tracing the sign @. Let's go {} in time.", "forward", "backward"),
        (
            "Draw up a sequence for @, placing each example {} later examples.",
            "before",
            "after",
        ),
        (
            "I'd like to see how @ changed. Put the earlier drawings on the {}.",
            "left",
            "right",
        ),
        (
            "On my handout the {} form should go first. Can you show @ in that order?",
            "earliest",
            "latest",
        ),
        (
            "Can you line up the different ways of writing @ so they get {}?",
            "more recent",
            "older",
        ),
        (
            "How did people write @ in different periods? Please {} with the modern end.",
            "finish",
            "start",
        ),
        (
            "Could you take me through the examples under @ in {} order?",
            "chronological",
            "reverse chronological",
        ),
        (
            "I need some images for a talk on @. Start with the {} ones, please.",
            "ancient",
            "recent",
        ),
        (
            "Could I get all the forms you have for @? Read them {}.",
            "from early to late",
            "from late to early",
        ),
        (
            "What is the history of @ in pictures? I'd like to see {} before the rest.",
            "the first attestation",
            "the last attestation",
        ),
        (
            "Can you show how @ was written, with the most recent shape on the {}?",
            "right",
            "left",
        ),
        (
            "Take @ as an example. Which forms do we find if we work {}?",
            "from the past towards today",
            "from today towards the past",
        ),
        (
            "@ caught my eye. Could you show me the drawings with {} first?",
            "older scripts",
            "newer scripts",
        ),
    )
)
ZH = pairs(
    (
        ("课上讲到@，能把不同年代的写法按{}给我看一下吗？", "时间先后", "时间倒序"),
        ("我第一次看到@的时候没认出来。请把各种写法{}摆好。", "由古至今", "由今及古"),
        ("我想看一个字的变化，就是@。请{}。", "先展示年代最早的", "先展示年代最晚的"),
        ("有没有关于“@”的演变图？把{}那种写法放在末尾吧。", "最近的", "最早的"),
        ("书里@的几种写法能不能放在一起？{}的在左边。", "早期", "后期"),
        ("@以前长什么样呢？给我一组图片，{}。", "越靠后越接近今天", "越靠后越接近古代"),
        ("为了做笔记，请按照{}的顺序列出@的图片。", "先古后今", "先今后古"),
        (
            "同学问我@是怎么一步步变过来的，你能{}展示吗？",
            "按年代往后",
            "倒着按年代往前",
        ),
        ("请把每个时期的@都写给我看，{}的先写。", "年代久远", "年代较近"),
        ("今天读到一个字：@。我想{}看看它各个时期的写法。", "从古往今", "从今往古"),
        (
            "做展板想用到@的字形资料，麻烦{}列举一下。",
            "按时间从早到晚",
            "按时间从晚到早",
        ),
        ("@的字形演变可以用图表示吗？第一张选{}。", "最古老的记录", "最近的记录"),
        ("谁能给我找找@在古书里的不同样子？{}放在最后。", "晚期形式", "早期形式"),
        ("麻烦把@字的历代样子摆成一排，{}。", "先古代再现代", "先现代再古代"),
        (
            "我要做一张字形对照表，选的是@字。{}。",
            "请按出现的时间正序排",
            "请按出现的时间倒序排",
        ),
        (
            "请帮我整理一下「@」的字形图，{}。",
            "从最初的形态一直排到今天",
            "从今天的形态往回排到最初",
        ),
    )
)
