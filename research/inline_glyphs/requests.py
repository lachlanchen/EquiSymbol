"""Task wording. Used in preparing instructions, never in an answering path."""

from hashlib import sha256
from research.visual_library.phrasing import NAMES


def rank(*parts):
    return sha256(
        "/".join(("inline", "1200362", *map(str, parts))).encode()
    ).hexdigest()


def pick(*parts):
    return int(rank(*parts), 16)


def phrase(head, ops, zh, review, style):
    # Each clause describes only a visible label and an output role.
    # The two roles may refer to different pieces on the same page.
    verbs = (
        (
            ("type the {x}", "copy the {x} as an image"),
            ("照录{x}的文字", "贴出{x}那一栏的图"),
        ),
        (
            ("write out the {x} in text", "show the original image of the {x}"),
            ("打出{x}的内容", "展示{x}的原图"),
        ),
        (
            ("transcribe the {x}", "return the {x} exactly as pictured"),
            ("用文字写出{x}", "把{x}原样贴出来"),
        ),
    )
    held = (
        (
            ("type out the {x} exactly", "give me a picture of the {x}"),
            ("把{x}逐字打出来", "把{x}那格作为图片给我"),
        ),
        (
            ("spell out the {x} as text", "include the actual image of the {x}"),
            ("用文本抄下{x}", "附上图中{x}的原样"),
        ),
        (
            ("copy the {x} in plain text", "quote the {x} as a picture"),
            ("按原文输入{x}", "直接给我{x}的图像"),
        ),
    )
    part = []
    for j, (k, pic) in enumerate(ops):
        style_id = (style // (3**j)) % 3
        part.append(
            (held if review else verbs)[style_id][zh][pic].format(x=NAMES[k][zh])
        )
    if zh:
        start = (
            (
                "关于「" + head + "」，请",
                "查一下" + head + "。我要你",
                "查「" + head + "」时请",
            )[style % 3]
            if review
            else (
                "请查" + head + "，",
                "「" + head + "」这个条目里，请",
                "看一下" + head + "这一页。请",
            )[style % 3]
        )
        sep = (
            ("，接着" if style % 2 else "，然后")
            if review
            else ("，再" if style % 2 else "，然后")
        )
        return start + sep.join(part) + "。"
    start = (
        (
            f"Looking up {head}, could you ",
            f"For the headword {head}, please ",
            f"From the entry for {head}, ",
        )[style % 3]
        if review
        else (
            f"For {head}, ",
            f"From the page for {head}, please ",
            f"Look up {head}. Please ",
        )[style % 3]
    )
    sep = ", then " if review else (", then " if style % 2 else ", and then ")
    return start + sep.join(part) + ("?" if start.endswith("could you ") else ".")


def turns(head, key, role_sets, review):
    flip = pick(key, "language") % 2
    for variant, ops in enumerate(role_sets):
        languages = [0, 1] if variant < 2 and review else [(flip + variant) % 2]
        for zh in languages:
            style = pick(key, variant, zh, "style")
            yield dict(
                text=phrase(head, ops, zh, review, style),
                variant=variant,
                zh=zh,
                ops=ops,
                serif=review,
                damage=1 + style % 31 if review or style % 4 == 2 else 0,
            )
