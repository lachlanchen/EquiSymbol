"""Choose pairs whose differently shaped subjects can exchange roles in one frame."""

from itertools import combinations

from radial.stream_folio import png
from research.point_and_read import render
from . import study as s
from .study import p, c


def wording(lang, i, fields):
    def name(key):
        return p.volume.STAGES[key].rsplit(" ", 1)[int(lang == "zh")]

    a, b = map(name, fields)
    h = render.MARK
    if lang == "zh":
        return [
            f"{h}从古到今写法有哪些不同？选出{a}和{b}来。",
            f"只画{h}这个汉字。最左边是{a}，右边是{b}。",
            f"第一张图用{a}，第二张改用{b}。我要查“{h}”。",
            f"能替我找一下{h}吗？这次的排列是{a}、{b}。",
            f"我感兴趣的是「{h}」的{a}，还要一张{b}。",
            f"按顺序画两张古文字，{a}在先，接着{b}。请画{h}。",
            f"{h}有好些种写法吧。请先出示{a}，然后是{b}。",
            f"麻烦把《{h}》的两种字体并排给我看。左{a}右{b}。",
            f"我需要{a}、{b}各一个图例，内容都写成{h}字。",
            f"把{h}画在两张卡片上。头一张用{a}，另一张用{b}。",
            f"请问‘{h}’的{a}和{b}这两张图能找到吗？",
            f"要照{a}到{b}的次序，给我展示这个字：{h}。",
        ][i]
    return [
        f"{h} is the glyph. Put a sample of {a} on the left and {b} on the right.",
        f"Find both pictures for {h}, beginning with {a}, followed by {b}.",
        f"The order on my cards is {a} then {b}. Use the sign {h}.",
        f"For a class on {h}, could you supply the {a} and the {b} shapes?",
        f"Try this sign: {h}. I'd like the {a} picture before the {b} one.",
        f"Lay out {a} first and {b} second. My choice of character is {h}.",
        f"{h} has many forms. I need {a}, with {b} appearing after it.",
        f"What did the symbol {h} look like in {a} and in {b}, in that order?",
        f"Give me a pair of sketches, one for {a} and one for {b}. Both are for {h}.",
        f"Display {h} twice for comparison. Use {a} first and {b} on the right.",
        f"Let us take the character {h} as an example. Please copy {a} and then {b}.",
        f"May I see the {a} form followed by the {b} form for the character {h}?",
    ][i]


def families(book, previous, first):
    def rank(h):
        return c.digest("subject-v1/" + h)

    def art(h):
        return {z["raster"] for z in book.entries[h].pictures}

    def labels(h):
        return {z["stage"] for z in book.entries[h].pictures}

    denied = set("馬日山木水火") | {
        z["head"] for z in previous["people"] + first["panel"]
    }
    used = set().union(*(art(h) for h in denied if h in book.entries))
    pool = sorted(
        [
            h
            for h, z in book.entries.items()
            if h not in denied
            and len(art(h)) == len(z.pictures) >= 2
            and not art(h) & used
        ],
        key=rank,
    )
    result = []
    for j, h in enumerate(pool):
        if used & art(h):
            continue
        other = next(
            (
                t
                for t in pool[j + 1 :]
                if not art(t) & (used | art(h)) and len(labels(t) & labels(h)) >= 2
            ),
            None,
        )
        if other is None:
            continue
        a, b = min(
            combinations(sorted(labels(h) & labels(other)), 2),
            key=lambda k: c.digest("/".join(["requested-v1", h, other, *k])),
        )
        members = []
        for who in (h, other):
            t = p.prior.table(book, who)
            pictures = {r.field: r.ink.digest for r in t.rows}
            missing = min(
                set(p.volume.STAGES) - pictures.keys(),
                key=lambda k: c.digest(f"not-shown-v1/{who}/{k}"),
            )
            members.append(
                dict(
                    head=who,
                    rank=rank(who),
                    rasters=sorted(art(who)),
                    pictures=pictures,
                    missing=missing,
                )
            )
            used.update(art(who))
            denied.add(who)
        result.append(dict(group=len(result), pair=[a, b], members=members))
        if len(result) == 48:
            break
    assert len(result) >= 32
    training = sorted(h for h in book.entries if h not in denied and not art(h) & used)
    return result, training


def emit(stem, h, dmg, erase):
    text, plain, box = render.printed(stem, h)
    _, second, b = render.printed(stem, h, True)
    serif, _ = render.photograph(second, b, dmg)
    photos = dict(standard=png(plain), serif=png(serif))
    if erase:
        plain.paste("white", box)
        photos["erased"] = png(plain)
    return text, box, photos


def main():
    t, b = s.begin("reservation", s.R / "reserve.py", p.prior.path("reservation"))
    old = p.read("reservation", s.PREVIOUS)
    first = p.prior.read("reservation", p.PREVIOUS)
    book = p.atlas.Atlas()
    groups, training = families(book, old, first)
    rows = []
    excludes = {z["text"] for z in old["cases"]} | {
        z["question"] for z in first["queries"]
    }
    s.B.mkdir()
    for i, g in enumerate(groups):
        for j, u in enumerate(g["members"]):
            a, z = g["pair"]
            for lang in ("en", "zh"):
                for order, fields in (
                    ("first", [a, z]),
                    ("second", [z, a]),
                    ("absent", [a, u["missing"]]),
                ):
                    stem = wording(lang, i % 12, fields)
                    damage = 1 + (i // 12 + i % 12) % 6
                    text, box, pics = emit(stem, u["head"], damage, order != "absent")
                    assert text not in excludes
                    excludes.add(text)
                    n = len(rows)
                    files = {}
                    for key, payload in pics.items():
                        files[key] = c.install(
                            s.B / f"{n}-{key}.png", lambda out: out.write(payload)
                        )
                    rows.append(
                        dict(
                            index=n,
                            family=2 * i + j,
                            group=i,
                            member=j,
                            lang=lang,
                            style=i % 12,
                            order=order,
                            fields=fields,
                            text=text,
                            stem=stem,
                            box=box,
                            damage=damage,
                            files=files,
                        )
                    )
    s.publish(
        "reservation",
        t,
        b,
        groups=groups,
        train=training,
        cases=rows,
        keys=p.prior.alphabet(),
        photos=sum(len(r["files"]) for r in rows),
    )


if __name__ == "__main__":
    main()
