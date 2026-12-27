"""Print two subjects and a blank in each frame. Only the images go to the reader."""

from collections import Counter
import random
import sys
from time import perf_counter
import numpy as np
from research.named_drawings.prepare import TERMS
from research.point_and_read import prepare as base, render
from . import study as s
from .study import c, p


def sentence(r, lang, fields):
    c = r.choice
    if fields and r.random() < 0.42:
        return base.frame(r, lang, fields)
    h = render.MARK
    labels = [c(TERMS[lang][k]) for k in fields]
    if lang == "zh":
        subject = c(
            [
                h,
                h,
                h,
                h,
                "‘" + h + "’",
                "“" + h + "”",
                "「" + h + "」",
                "『" + h + "』",
                "汉字" + h,
            ]
        )
        intro = c(
            [
                "",
                "",
                "",
                "为了备课，",
                "能不能",
                "可不可以",
                "请",
                "今天我想",
                "这次请",
                "现在我们来",
                "我想请你",
                "想请老师",
                "我们要",
                "想让你",
                "我打算",
                "大家想",
                "能否",
                "麻烦你",
                "不妨",
                "有空的话请",
            ]
        )
        ask = c(
            [
                "画一下",
                "给我看看",
                "描出",
                "展示",
                "找一下",
                "比较一下",
                "列出",
                "查一下",
                "显示",
                "给出",
                "找出",
                "给我看一下",
                "打印",
                "画出",
                "抄一下",
                "画一画",
                "描摹",
                "找一找",
            ]
        )
        end = c(
            [
                "。",
                "！",
                "？",
                "。谢谢你。",
                "。谢谢。",
                "，可以吗？",
                "，好吗？",
                "。我想抄在笔记上。",
                "，感谢！",
            ]
        )
        if not labels:
            request = subject + c(
                [
                    "的来历",
                    "的读音",
                    "的古字",
                    "的意思",
                    "这个字",
                    "的字形",
                    "在古代的模样",
                    "字的字源",
                    "的演变过程",
                    "最早的写法",
                    "的偏旁",
                    "的含义",
                ]
            )
            return (
                intro
                + c(["看看", "找一找", "查查", "研究一下", "介绍一下", "了解一下"])
                + request
                + end
            )
        labels = [
            c([k, k, k, k + "的字形", k + "的样子", k + "的原图"]) for k in labels
        ]
        join = c(
            [
                "、",
                "和",
                "与",
                "，接着看",
                "，还有",
                "，然后是",
                "，下一幅是",
                "和",
                "，接下来是",
                "，再放",
                "，再给出",
                "，然后来张",
                "，下一项是",
                "，再用",
                "，再画",
            ]
        )
        group = join.join(labels)
        body = c(
            [
                intro
                + ask
                + subject
                + c(
                    ["的", "在书上的", "的图片：", "的原图，依次是", "，依次是", "，用"]
                )
                + group,
                subject
                + c(
                    [
                        "如何写？",
                        "是什么字？",
                        "怎么写？",
                        "在过去是啥样？",
                        "的写法我没见过。",
                        "这个字，",
                        "有几种字形？",
                        "好像很有趣。",
                        "古时候是什么样？",
                        "能写出来吗？",
                        "的写法比较特别。",
                        "，",
                        "字是我的问题。",
                    ]
                )
                + intro
                + ask
                + group,
                intro
                + ask
                + group
                + c(
                    [
                        "。要找的是",
                        "。都用",
                        "，就选一个字：",
                        "，用这个字",
                        "。要的是",
                        "。查一下",
                        "，例字是",
                        "。我的字是",
                        "。选字：",
                        "。画的字叫",
                    ]
                )
                + subject,
                c(
                    [
                        "把",
                        "请把",
                        "麻烦你把",
                        "能不能把",
                        "想请你把",
                        "我们想把",
                        "不妨把",
                        "这次把",
                        "我打算把",
                    ]
                )
                + subject
                + c(
                    [
                        "画出来，",
                        "写在纸上，",
                        "写成古字，",
                        "当成例子，",
                        "列出来。",
                        "当作题目，",
                        "分行写，",
                        "做个比较。",
                        "做成字卡，",
                    ]
                )
                + c(
                    [
                        "先给",
                        "用",
                        "依次展示",
                        "我需要",
                        "要求用",
                        "我要看",
                        "给我看",
                        "想比较",
                        "给出",
                        "列出",
                    ]
                )
                + group,
                c(
                    [
                        "我读到",
                        "我的名字里有",
                        "请注意",
                        "课本上印了",
                        "我想讲讲",
                        "我挑的字是",
                        "我喜欢",
                        "我查的是",
                        "这次是",
                    ]
                )
                + subject
                + c(["。", "，", "这个字。"])
                + intro
                + ask
                + group,
            ]
        )
        return (
            body
            + c(
                [
                    "",
                    "",
                    "",
                    "。请按顺序来",
                    "。别带文字",
                    "。我只想看原图",
                    "，各一幅图",
                    "，请保留原来的笔画",
                ]
            )
            + end
        )
    subject = c(
        [
            h,
            h,
            h,
            "the sign " + h,
            "the character " + h,
            "'" + h + "'",
            "the glyph " + h,
        ]
    )
    start = c(
        [
            "Please ",
            "",
            "Quick question. ",
            "Could you ",
            "Can you ",
            "Would you ",
            "For a talk I need you to ",
            "I want you to ",
            "Now ",
            "Let's ",
            "Help me ",
            "Please help me ",
            "As a test, ",
            "Will you ",
        ]
    )
    act = c(
        [
            "draw",
            "show",
            "find",
            "look up",
            "bring up",
            "compare",
            "pull up",
            "give me",
            "print",
            "illustrate",
            "copy",
            "write",
            "display",
            "list",
            "get",
        ]
    )
    end = c([".", "?", ". Thanks!", " for me.", " please.", " for my notes."])
    if not labels:
        return (
            start
            + c(["show", "tell me about", "explain", "discuss"])
            + c(
                [
                    " the history of ",
                    " the shape of ",
                    " the origins of ",
                    " the pronunciation of ",
                    " the old drawings of ",
                    " the meaning of ",
                ]
            )
            + subject
            + end
        )
    labels = [
        c([k, k, k.title(), k.upper(), k + " form", "the " + k + " version"])
        for k in labels
    ]
    line = c(
        [
            ", ",
            " and ",
            ", next ",
            ", next ",
            ", then ",
            " followed by ",
            " and afterwards ",
            " / ",
            " before ",
            " then ",
        ]
    ).join(labels)

    def cap(words):
        return words[:1].upper() + words[1:]

    body = c(
        [
            start
            + act
            + " "
            + subject
            + c(
                [
                    " in ",
                    ", using ",
                    " as ",
                    ", once per form. Use ",
                    " written in ",
                    ". The order I need is ",
                ]
            )
            + line,
            subject
            + c(
                [
                    " is my subject. ",
                    " is the example here. ",
                    " is the one. ",
                    ". ",
                    " is what I am looking for. ",
                    ". For this one, ",
                ]
            )
            + cap(start + act)
            + " "
            + line,
            start
            + act
            + " "
            + line
            + c(
                [
                    ". Use ",
                    ". Pick ",
                    " for ",
                    ". Focus on ",
                    ". This is for ",
                    " applied to ",
                ]
            )
            + subject,
            c(["Choose ", "Look at ", "Use ", "I am working on ", "I'm studying "])
            + subject
            + ". "
            + cap(start + act)
            + " "
            + line,
        ]
    )
    return (
        cap(body)
        + end
        + c(
            [
                "",
                "",
                "",
                " In that order.",
                " I just want the pictures.",
                " No commentary.",
                " Keep the original lines.",
            ]
        )
    )


def teachings(rng, plan):
    excluded = {x["stem"] for x in plan["cases"]}
    denied = {x["text"] for x in plan["cases"]} | {
        x["text"] for x in p.read("reservation", s.PREVIOUS)["cases"]
    }
    for i in range(s.N):
        lang = ("en", "zh")[i % 2]
        attempts = 0
        while True:
            attempts += 1
            if attempts > 100:
                raise ValueError("Insufficient variation in frame generator")
            fields = rng.sample(
                sorted(plan["keys"]), rng.choices([0, 1, 2, 3], [1, 2, 6, 2])[0]
            )
            frame = sentence(rng, lang, fields)
            subjects = rng.sample(plan["train"], 2)
            if frame in excluded or any(
                frame.replace(render.MARK, h) in denied for h in subjects
            ):
                continue
            assert frame.count(render.MARK) == 1
            excluded.add(frame)
            denied.update(frame.replace(render.MARK, h) for h in subjects)
            break
        yield (
            i,
            lang,
            frame,
            fields,
            subjects,
            bool(rng.getrandbits(1)),
            rng.choice([526, 642, 800, 928, 928, 1032, 1220]),
            rng.choice([0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6]),
        )


def paired_print(frame, subjects, serif, width):
    """Align the pair to its wider original advance, preserving both rasters."""
    from equisymbol.visual_dialogue import ink

    assert len(subjects) == 2
    tiles = [ink.letter(h, serif) for h in subjects]
    anchor = int(tiles[1].width > tiles[0].width)
    _, original, box = render.printed(frame, subjects[anchor], serif, width)
    left, top, right, bottom = box
    blank = original.copy()
    blank.paste("white", box)
    views = []
    for t in tiles:
        im, gap = ink.shape(t.width, t.height, t.rgba)
        assert not gap and im.height == bottom - top and im.width <= right - left
        x = left + (right - left - im.width) // 2
        picture = blank.copy()
        picture.paste(im, (x, top))
        assert picture.crop((x, top, x + im.width, bottom)).tobytes() == im.tobytes()
        views.append(picture)
    assert views[anchor].tobytes() == original.tobytes()
    return views, box


def photos(frame, subjects, serif, width, damage):
    blanks = []
    xs = []
    coords = []
    images, box = paired_print(frame, subjects, serif, width)
    for image in images:
        photo, target = render.photograph(image, box, damage)
        strip = p.m.unroll(photo)
        xy = strip.target(*target)
        assert strip.focus(*xy) is not None
        xs.append(strip.ink)
        coords.append(xy)
        image.paste("white", box)
        blanks.append(image)
    assert (
        blanks[0].size == blanks[1].size and blanks[0].tobytes() == blanks[1].tobytes()
    )
    blank = p.m.unroll(render.photograph(blanks[0], box, damage)[0])
    assert blank.focus(p.m.WIDTH - 4, 16) is None
    xs.append(blank.ink)
    return np.stack(xs), coords


def main(pin):
    t, b = s.begin(
        "data",
        s.R / "prepare.py",
        s.A / "registration-width.md",
        p.R / "prepare.py",
        p.prior.R / "prepare.py",
        s.path("reproduction"),
        s.path("reservation"),
    )
    check = s.read("reproduction", pin)
    assert check["verified"]
    plan = s.read("reservation", check["reservation"])
    frames = np.empty((s.N, 3, 32, p.m.WIDTH), np.uint8)
    targets = np.zeros((s.N, 3), np.int64)
    points = np.empty((s.N, 2, 2), np.float32)
    alpha = sorted(plan["keys"].values())
    rows = []
    tick = perf_counter()
    for i, lang, stem, fields, subjects, serif, width, damage in teachings(
        random.Random(s.SEED), plan
    ):
        frames[i], points[i] = photos(stem, subjects, serif, width, damage)
        targets[i, : len(fields)] = [1 + alpha.index(plan["keys"][f]) for f in fields]
        rows.append(
            dict(
                group=i,
                lang=lang,
                template=c.digest(stem),
                heads=subjects,
                serif=serif,
                width=width,
                damage=damage,
                fields=fields,
                strip=[c.digest(x.tobytes()) for x in frames[i]],
            )
        )
        if (i + 1) % 2048 == 0:
            print(i + 1, round(perf_counter() - tick, 2), flush=True)
    assert len(set(r["template"] for r in rows)) == len(rows) == s.N
    roster = c.rows(s.W / "teaching.jsonl.gz", rows)
    training = c.install(
        s.DATA, lambda out: np.savez(out, frames=frames, labels=targets, xy=points)
    )
    s.publish(
        "data",
        t,
        b,
        reservation=check["reservation"],
        reproduction=pin,
        training=training,
        alphabet=alpha,
        frames=s.N,
        views=3 * s.N,
        roster=roster,
        heads=len({h for r in rows for h in r["heads"]}),
        different=sum(len(set(r["strip"])) == 3 for r in rows),
        padded=sum(
            len({render.ink.letter(h, r["serif"]).width for h in r["heads"]}) > 1
            for r in rows
        ),
        lengths=Counter(len(r["fields"]) for r in rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
