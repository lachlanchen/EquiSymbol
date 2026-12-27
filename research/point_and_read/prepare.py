"""Both targets come from rendering. Model inputs contain only optical density."""

import random
from collections import Counter
from time import perf_counter
import sys
import numpy as np
from research.named_drawings.prepare import TERMS, training
from . import render, study as s
from .study import c


def frame(r, lang, fields):
    h = render.MARK
    c = r.choice
    if not fields or r.random() < 0.35:
        sentence = training(r, lang, h, fields)
        if lang == "en":
            sentence = c([sentence, sentence, sentence.title(), sentence.upper()])
        return sentence
    names = [c(TERMS[lang][a]) for a in fields]
    if lang == "en":
        names = [
            c([n, n, n[0].upper() + n[1:], n.title(), n.title(), n.upper()])
            for n in names
        ]
        title = c(
            [
                h,
                "“" + h + "”",
                "the symbol " + h,
                "the character " + h,
                "'" + h + "'",
                "the form written " + h,
            ]
        )
        prefix = c(
            [
                "",
                "Hello! ",
                "If it is possible, ",
                "Could you help me, please? ",
                "For a project, ",
                "Here is my request. ",
                "Can I ask a question? ",
            ]
        )
        suffix = c(
            [
                "",
                " Please be careful.",
                " I only want the pictures.",
                " Include both the original and a short comment.",
                " Thanks!",
                " Keep my order.",
                " The drawings are enough.",
            ]
        )
        words = [
            c(
                [
                    n,
                    n,
                    n,
                    n + " form",
                    "a " + n + " picture",
                    n + " writing",
                    "the " + n + " drawing",
                    n + " example",
                ]
            )
            for n in names
        ]
        series = c(
            [
                ", ",
                " and ",
                ", then ",
                " followed by ",
                " then ",
                " / ",
                " first. After that, ",
                " to the left of ",
                ", alongside ",
                ", with the following one ",
            ]
        ).join(words)
        return (
            prefix
            + c(
                [
                    f"Show me {title} in this order: {series}.",
                    f"Which pictures are there of {title}? I want {series}.",
                    f"Write {series}. The sign is {title}.",
                    f"I am looking for the following versions of {title}: {series}.",
                    f"{title}. {series}.",
                    f"What about {title} as {series}?",
                    f"Could I have the pictures of {title}? {series}.",
                    f"How do I draw {title} using {series}?",
                    f"Try the following examples for me. {series}. I mean {title}.",
                ]
            )
            + suffix
        )
    title = c(
        [
            h,
            h,
            h,
            "“" + h + "”",
            "『" + h + "』",
            "「" + h + "」",
            "汉字" + h,
            "这个字" + h,
        ]
    )
    words = [c([n, n, n, n + "图", n + "的图", n + "字形", "一张" + n]) for n in names]
    labels = c(
        [
            "、",
            "和",
            "，之后是",
            "；再用",
            "和",
            "，然后给我",
            "，后面再来",
            "，下一张是",
            "，再看看",
            "，再画",
            "，接着是",
            "与",
            "，后面放",
            "，接着看一看",
        ]
    ).join(words)
    return (
        c(
            [
                "",
                "您好！",
                "为了做一个比较，",
                "不太了解这个问题，",
                "可否帮我看看，",
                "我正在学写字。",
            ]
        )
        + c(
            [
                f"怎么查到{title}的{labels}？",
                f"{title}有哪些写法？{labels}。",
                f"我想了解{labels}。字头是{title}。",
                f"书中{title}的图能看看吗？先来{labels}。",
                f"看看{title}，顺序为{labels}。",
                f"把{title}的图给我，先来{labels}。",
                f"我要{labels}。我想查{title}。",
                f"能否给我{title}的{labels}？",
                f"查字：{title}。把{labels}放在一起。",
            ]
        )
        + c(
            [
                "",
                "请简略说明。",
                "只看原图。",
                "请把它们按顺序发给我。",
                "不要文字。",
                "谢谢！",
            ]
        )
    )


def main(pin):
    t, b = s.begin(
        "data",
        s.R / "prepare.py",
        s.R / "render.py",
        s.prior.R / "prepare.py",
        s.path("reproduction"),
    )
    v = s.read("reproduction", pin)
    assert v["verified"]
    d = s.read("reservation", v["reservation"])
    denied = {q["text"] for q in d["cases"]}
    rng = random.Random(s.SEED)
    alpha = sorted(d["keys"].values())
    inputs = np.empty((s.N, s.m.HEIGHT, s.m.WIDTH), np.uint8)
    targets = np.zeros((s.N, 3), np.int64)
    xy = np.zeros((s.N, 2), np.float32)
    seen = set()
    labels = []
    tick = perf_counter()
    for i in range(s.N):
        lang = ("en", "zh")[i % 2]
        while True:
            h = rng.choice(d["train"])
            fields = rng.sample(
                sorted(d["keys"]), rng.choices([0, 1, 2, 3], [1, 2, 5, 2])[0]
            )
            text = frame(rng, lang, fields)
            actual = text.replace(render.MARK, h)
            if actual not in seen:
                break
        assert actual not in denied
        seen.add(actual)
        serif = bool(rng.getrandbits(1))
        damage = rng.choice([0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6])
        width = rng.choice([526, 642, 800, 928, 928, 1032, 1220])
        val, clean, box = render.printed(text, h, serif, width)
        photo, point = render.photograph(clean, box, damage)
        strip = s.m.unroll(photo)
        centre = strip.target(*point)
        assert np.allclose(
            strip.focus(*centre),
            (
                point[0],
                point[1] + 32 + (point[0] - strip.frame.width // 2) * strip.shear,
            ),
        )
        inputs[i] = strip.ink
        xy[i] = centre
        targets[i, : len(fields)] = [1 + alpha.index(d["keys"][z]) for z in fields]
        labels.append(
            dict(
                text=c.digest(val),
                lang=lang,
                head=h,
                fields=fields,
                serif=serif,
                damage=damage,
                width=width,
                point=centre,
                strip=c.digest(strip.ink.tobytes()),
            )
        )
        if (i + 1) % 4096 == 0:
            print(i + 1, round(perf_counter() - tick, 2), flush=True)
    training = c.install(
        s.DATA, lambda out: np.savez(out, frames=inputs, labels=targets, xy=xy)
    )
    roster = c.rows(s.W / "labels.jsonl.gz", labels)
    heads = {r["head"] for r in labels}
    assert heads <= set(d["train"])
    s.publish(
        "data",
        t,
        b,
        reproduction=pin,
        reservation=v["reservation"],
        training=training,
        alphabet=alpha,
        examples=s.N,
        heads=len(heads),
        roster=roster,
        distinct=len(seen),
        lengths=Counter(len(x["fields"]) for x in labels),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
