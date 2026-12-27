"""Reserve held headings and both language panels before fitting."""

from itertools import combinations
from collections import Counter

from equisymbol.visual_dialogue import ink
from radial.stream_folio import png
from . import study as s
from .study import c


def render(h, fields, lang, style):
    a, b = fields
    if lang == "zh":
        return [
            f"我在查“{h}”的字形。请先给我{a}，然后给我{b}，只发这两张原图。",
            f"“{h}”的{a}、{b}分别长什么样？按我写的顺序展示原图。",
            f"把“{h}”的两种写法摆在一起：左边放{a}，右边放{b}。请只给字形。",
            f"找出“{h}”的{a}和{b}，依次贴出这两幅图就好。",
        ][style]
    return [
        f"For the character {h}, could I see the {a} form first, followed by the {b} form? Only the two pictures.",
        f"How was {h} written in {a} and {b}? Return only those pictures in the order I listed.",
        f"Put two versions of {h} side by side. On the left, {a}. On the right, {b}. Show only the pictures.",
        f"Please show {h} in these two forms in the given order, using just the original drawings: {a}, {b}.",
    ][style]


def selection(book):
    occupied = set()
    panel = []
    for h in sorted(book.entries, key=lambda x: c.digest("named-v1/" + x)):
        page = book.entries[h]
        p = page.pictures
        if h in "馬日山木水火" or len(p) < 2:
            continue
        keys = {a["raster"] for a in p}
        if len(keys) != len(p) or keys & occupied:
            continue
        tab = s.table(book, h)
        assert len(tab.rows) == len(p)
        fields = min(
            combinations(sorted(a["stage"] for a in p), 2),
            key=lambda key: c.digest("/".join(("pair-v1", h, *key))),
        )
        panel.append(dict(head=h, drawings=len(p), fields=fields, rasters=sorted(keys)))
        occupied.update(keys)
        if len(panel) == 48:
            break
    assert len(panel) >= 32
    allowed = sorted(
        h
        for h, v in book.entries.items()
        if h not in "馬日山木水火"
        and not any(a["raster"] in occupied for a in v.pictures)
    )
    assert not set(allowed) & {r["head"] for r in panel}
    return panel, allowed


def main():
    t, b = s.begin("reservation", s.R / "reserve.py")
    book = s.atlas.Atlas()
    panel, train = selection(book)
    assert not s.BANK.exists()
    s.BANK.mkdir()
    keys = s.alphabet()
    cases = []
    for i, r in enumerate(panel):
        head = r["head"]
        st = r["fields"]
        tab = s.table(book, head)
        pg, boxes = tab.render()
        from equisymbol.visual_dialogue.visual_order import labels

        assert all(
            s.m.key(x) == keys[y.field]
            for x, y in zip(labels(pg, boxes), tab.rows, strict=True)
        )
        for lang in ("en", "zh"):
            style = i % 4
            for rev in (False, True):
                chosen = st[::-1] if rev else st
                words = [
                    s.volume.STAGES[k].rsplit(" ", 1)[int(lang == "zh")] for k in chosen
                ]
                q = render(head, words, lang, style)
                idx = len(cases)
                files = {}
                for side, im in [
                    ("normal", ink.snapshot(q)),
                    ("serif", ink.snapshot(q, serif=True, damage=1 + (i % 6))),
                ]:
                    payload = png(im)
                    files[side] = c.install(
                        s.BANK / f"{idx}-{side}.png", lambda out: out.write(payload)
                    )
                cases.append(
                    dict(
                        index=idx,
                        family=i,
                        lang=lang,
                        style=style,
                        reverse=rev,
                        question=q,
                        files=files,
                        fields=chosen,
                    )
                )
    assert len({p for x in cases for p in x["files"].values()}) == len(cases) * 2
    s.publish(
        "reservation",
        t,
        b,
        headings=len(book.entries),
        illustrated=book.counts,
        keys=keys,
        panel=panel,
        allowed=train,
        queries=cases,
        counts=Counter(str(x["drawings"]) for x in panel),
    )


if __name__ == "__main__":
    main()
