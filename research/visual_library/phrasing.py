"""Separate teaching and assessment questions. Never imported during inference."""

from .shapes import choose, title_key

# Native forms are quoted from the addressed picture inventory. Keep the six
# distinctions used by the earlier history study. One subject per question.
NAMES = {
    "oracle": ("oracle bone", "甲骨文"),
    "bronze": ("bronze inscription", "金文"),
    "spring_autumn": ("Spring and Autumn", "春秋文字"),
    "warring_states": ("Warring States", "战国文字"),
    "seal": ("seal script", "篆书"),
    "clerical": ("clerical script", "隶书"),
    "Mandarin": ("Mandarin pinyin", "普通话拼音"),
    "definition": ("definition", "英语释义"),
    "original meaning": ("original meaning", "本义"),
    "analysis": ("structural analysis", "结构分析"),
    "glyph origin": ("glyph origin", "字形来历"),
    "說文": ("Shuowen entry", "说文解字的释文"),
    "formation": ("formation", "构词法"),
    "hint": ("memory hint", "记忆提示"),
    "parts": ("word parts", "词素"),
    "prefix": ("prefix", "前缀"),
    "suffix": ("suffix", "后缀"),
    "base": ("base", "词基"),
    "root": ("root", "词根"),
    "root gloss": ("root gloss", "词根释义"),
    "root form": ("root form", "词根原形"),
    "ancestor": ("ancestor", "祖形"),
    "examples": ("related examples", "相关例词"),
    "origin": ("etymology", "词源"),
    "source language": ("source language", "来源语言"),
    "source form": ("source form", "外来语原形"),
    "entry": ("printed dictionary entry", "纸质词典条目"),
    "meaning": ("meaning", "含义"),
    "type": ("morpheme type", "语素类型"),
    "language": ("language", "所属语言"),
    "decomposition": ("decomposition", "部件拆分"),
    "Cantonese": ("Cantonese reading", "粤语读音"),
    "radical": ("radical", "部首"),
    "strokes": ("stroke count", "笔画数"),
    "components": ("components", "构件"),
    "經文": ("text of the entry", "经文"),
    "段注": ("Duan commentary", "段注"),
}

EVALUATE = (
    (
        (
            "Trace the history of {w} for me. Show {a} before {b}, then give its Mandarin reading.",
            "I'm curious about {w}. Please put its {a} picture first, its {b} picture next, and the pinyin last.",
            "I came across {w}. Could I see its {a} and then its {b} form, followed by how to pronounce it?",
            "How was {w} written? I'd like the {a} and {b} forms in that sequence and finally tone-marked pinyin.",
        ),
        (
            "我想了解{w}字的演变。先放{a}，再放{b}，最后附上拼音。",
            "能找找{w}以前的写法吗？按{a}、{b}的顺序给我看，然后告诉我怎么读。",
            "{w}这个字的{a}和{b}长什么样？就按这个顺序，后面加上带调读音。",
            "最近在查{w}字，能不能把{a}放在{b}前面，末尾标出普通话读音？",
        ),
    ),
    (
        (
            "I ran into {w} while reading. Could you give me just its {a}?",
            "For the headword {w}, I'd like to see the {a} from your reference.",
            "I'm studying {w}. What does the book show for its {a}?",
            "In the dictionary, what's listed as the {a} for {w}?",
        ),
        (
            "书里出现了{w}，我想核对一下它的{a}，能摘给我看看吗？",
            "关于{w}这个词，请帮我查查它的{a}。",
            "只需要字典中{w}的{a}，别的先不用。",
            "能从参考书里找出{w}的{a}吗？",
        ),
    ),
)

PAIRS = (
    (
        "Show {w} in {a}, then {b}. Add the pinyin at the end.",
        "Could you illustrate the history of {w} with {a} and {b}, in order, and add the pronunciation?",
        "For {w} please return {a}, {b}, and Mandarin pinyin, in that order.",
        "I want pictures of {w}. First {a}, next {b}, and then tell me how to read it.",
        "What are the {a} and {b} forms of {w}? Finish with pinyin.",
        "Can you show me the {a} form followed by the {b} form for {w}? How do I say it?",
        "My question concerns {w}. Give me the {a} image, then the {b} image, followed by the reading.",
        "Put {a} before {b} for the character {w} and put Mandarin last.",
    ),
    (
        "{w}字的{a}和{b}，再加上拼音。",
        "给我看看{w}字的演变，按顺序给出{a}、{b}、拼音。",
        "想知道{w}的历史字形。请先展示{a}，接着是{b}，再告诉我读音。",
        "先{a}后{b}，末尾加上读音，查的是{w}。",
        "按下面的次序找出{w}的写法和读法：{a}、{b}、普通话拼音。",
        "帮我查一下汉字{w}。让{a}排在{b}之前，最后给出带调拼音。",
        "想问{w}是怎么演变的，能给我{a}、{b}和普通话读音吗？",
        "请展示汉字{w}在{a}和{b}里的样子，再注音。",
    ),
)
SINGLE = (
    (
        "What is the {a} for {w}?",
        "Look up {w} and show the {a}.",
        "Can you show me the {a} of {w}?",
        "{w} — just the {a}, please.",
        "I'd like the {a} listed under {w}.",
        "Quote the {a} for {w} from the book.",
        "Please find the {a} in the record for {w}.",
        "I want to know about {w}. Give its {a}.",
    ),
    (
        "查一下{w}的{a}。",
        "{w}的{a}是什么？",
        "能告诉我{w}的{a}吗？",
        "请从字典里摘出{w}的{a}。",
        "要查{a}，词目是{w}。",
        "你知道{w}的{a}吗？",
        "想问问{w}。把它的{a}找出来。",
        "请列出{w}的{a}。",
    ),
)


def marked(head, k, zh):
    a, b = (("", ""), ("“", "”"), ("「", "」") if zh else ('"', '"'), ("", ""))[k % 4]
    return a + head + b


def questions(row, held):
    key = title_key(row)
    signs = row["pool"] == "sign"
    title = row["title"]
    a, b = row["targets"]
    for zh in (0, 1):
        intro = marked(title, choose(key + "/quotes/" + str(zh)), zh)
        for j in range(2) if held else (int(row["rank"][-1], 16) % 2 ^ zh,):
            x, y = (a, b) if j == 0 else (b, a)
            seed = key + f"/{zh}/{j}"
            target = [x, y, "Mandarin"] if signs else [x]
            if held:
                bank = EVALUATE[int(not signs)][zh]
                # Keep wording fixed on the reversal, changing only the binding.
                k = choose(key + "/question/" + str(zh))
            else:
                k = choose(seed + "/source")
                if signs and k % 5 == 0:
                    target = [row["extra"] if row["extra"] else x]
                bank = PAIRS[zh] if len(target) > 1 else SINGLE[zh]
            text = bank[k % len(bank)].format(
                w=intro, a=NAMES[target[0]][zh], b=NAMES[y][zh]
            )
            yield dict(zh=zh, variant=j, text=text, fields=target)
