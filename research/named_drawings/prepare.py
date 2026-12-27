"""Construct rendered training questions. No held crops or documents enter the fit."""

from collections import Counter
import random
import sys
from time import perf_counter
import numpy as np

from equisymbol.visual_dialogue import ink
from . import study as s
from .study import c

TERMS = {
    "zh": dict(
        oracle=["甲骨文", "甲骨", "甲骨文字"],
        bronze=["金文", "钟鼎文", "金文字"],
        spring_autumn=["春秋", "春秋时期"],
        warring_states=["战国", "戰國"],
        seal=["篆文", "篆书", "小篆", "小篆体"],
        clerical=["隶书", "隸書", "隶体"],
    ),
    "en": dict(
        oracle=["oracle bone", "oracle-bone", "oracle bone script", "oracle bones"],
        bronze=["bronze", "bronze inscription", "bronze script"],
        spring_autumn=["Spring and Autumn", "Spring & Autumn"],
        warring_states=["Warring States", "Warring States script"],
        seal=["seal script", "small seal", "seal", "small seal script"],
        clerical=["clerical script", "clerical"],
    ),
}


def training(r, lang, h, fields):
    c = r.choice
    if not fields:
        if lang == "zh":
            return c(
                [
                    f"我想看「{h}」的不同写法。",
                    f"帮我翻译一下{h}。",
                    f"这个字的字源是什么？{h}",
                    f"请给我一个带有{h}的句子。",
                    f"{h}最早是什么形状？",
                ]
            )
        return c(
            [
                f"Where did {h} come from?",
                f"How old is the character {h}?",
                f"Please show me how to write {h}.",
                f"How do I pronounce {h} in Mandarin?",
                f"Show me a sentence with {h}.",
            ]
        )
    words = [c(TERMS[lang][k]) for k in fields]
    if lang == "en":
        words = [c([w, w.title(), w.lower(), w]) for w in words]
        items = c(
            [
                ", ",
                " then ",
                " followed by ",
                " / ",
                " and ",
                "; then ",
                " + ",
                ", and then ",
            ]
        ).join(words)
        a = c(
            [
                "Give",
                "List",
                "Copy",
                "Show",
                "Display",
                "Return",
                "I need",
                "I want to see",
                "I would like",
                "Please find",
            ]
        )
        b = c(
            [
                "",
                " in this order",
                " in sequence",
                " in order",
                " using only the drawings",
                " and no commentary",
                " and a short explanation",
            ]
        )
        return c(
            [
                f"{a} {items} for {h}{b}.",
                f"{a} {h} in {items}{b}.",
                f"{h}: {items}{b}.",
                f"For {h}, {a.lower()} the {items} pictures{b}.",
                f"Here is a character, {h}. {a} the {items} forms{b}.",
                f"How did they write {h} in {items}?",
                f"{items} — {h}. {a} these examples{b}.",
            ]
        )
    items = c(
        [
            "、",
            "和",
            "与",
            "，再来",
            "，再",
            "，接着",
            "然后",
            "；",
            "的字形和",
            "，后面是",
            " / ",
        ]
    ).join(words)
    title = c([h, "“" + h + "”", "「" + h + "」", h + "字"])
    a = c(["", "请", "请帮我", "能否", "麻烦你", "我想请你", "请按顺序", "帮我"])
    b = c(["给出", "列出", "发一下", "展示", "画", "找出", "排列", "摘出", "先写"])
    d = c(
        [
            "。",
            "图。",
            "原图。",
            "的写法。",
            "的样子。",
            "，谢谢！",
            "，再说说它们的区别。",
            "，只要原图。",
            "，不要加说明。",
        ]
    )
    return c(
        [
            f"{a}{b}{title}的{items}{d}",
            f"{title}，{a}{b}{items}{d}",
            f"查一下{title}：{items}{d}",
            f"{a}按照{items}的顺序{b}{title}{d}",
            f"想看{title}，{a}{b}{items}{d}",
            f"{items}里的{title}怎么写？",
            f"我正在学习汉字的历史，{a}{b}{title}的{items}{d}",
        ]
    )


def main(pin):
    t, b = s.begin("data", s.R / "prepare.py", s.path("reservation"))
    d = s.read("reservation", pin)
    r = random.Random(s.SEED)
    alphabet = sorted(d["keys"].values())
    assert s.alphabet() == d["keys"]
    denied = {row["question"] for row in d["queries"]}
    seen = set()
    rows = []
    photos = np.empty((s.N, s.m.HEIGHT, s.m.WIDTH), dtype=np.uint8)
    targets = np.zeros((s.N, 3), dtype=np.int64)
    tick = perf_counter()
    for i in range(s.N):
        lang = ("en", "zh")[i % 2]
        while True:
            h = r.choice(d["allowed"])
            k = r.choices([0, 1, 2, 3], [1, 2, 5, 2])[0]
            fields = r.sample(sorted(TERMS[lang]), k)
            text = training(r, lang, h, fields)
            if text not in seen:
                break
        assert text not in denied
        seen.add(text)
        serif = bool(r.getrandbits(1))
        damage = r.choice([0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6])
        width = r.choice([586, 720, 864, 928, 928, 1080])
        typed = ink.typeset(text, serif)
        photo = ink.compose(typed, width=width)
        if damage:
            photo = ink.snapshot(photo_to_bytes(photo), damage=damage)
        photos[i] = s.m.strip(photo)
        targets[i, :k] = [1 + alphabet.index(d["keys"][x]) for x in fields]
        rows.append(
            dict(
                text=c.digest(text),
                head=h,
                lang=lang,
                fields=fields,
                serif=serif,
                width=width,
                damage=damage,
                strip=c.digest(photos[i].tobytes()),
            )
        )
        if not (i + 1) % 2048:
            print("strips", i + 1, round(perf_counter() - tick, 1), flush=True)
    assert np.all(photos.max(axis=(1, 2)) > 0)
    roster = c.rows(s.W / "renders.jsonl.gz", rows)
    data = c.install(s.DATA, lambda f: np.savez(f, frames=photos, labels=targets))
    s.publish(
        "data",
        t,
        b,
        reservation=pin,
        training=data,
        roster=roster,
        examples=len(rows),
        lengths=Counter(str(len(x["fields"])) for x in rows),
        heads=len({x["head"] for x in rows}),
        alphabet=alphabet,
        distinct=len(set(x["strip"] for x in rows)),
    )


def photo_to_bytes(im):
    from io import BytesIO

    b = BytesIO()
    im.save(b, format="PNG", compress_level=1)
    return b.getvalue()


if __name__ == "__main__":
    main(*sys.argv[1:])
