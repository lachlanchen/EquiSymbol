"""Reserve new illustrated headings and all their image interventions."""

from itertools import combinations
from collections import Counter
from radial.stream_folio import png
from . import study as s, render
from .study import c


def stage(k, lang):
    en, zh = s.volume.STAGES[k].rsplit(" ", 1)
    return zh if lang == "zh" else en


def frame(lang, sty, fields):
    a, b = [stage(k, lang) for k in fields]
    h = render.MARK
    if lang == "zh":
        return [
            f"想请教一下，能把{h}的{a}、{b}按这个次序列出来吗？",
            f"我在查「{h}」。请先给一幅{a}的图，接下来给我{b}的图。",
            f"两张都要，{a}放前面，{b}在后面。查的字是“{h}”。",
            f"{h}在不同年代是怎样写的？给我看{a}，再给我看{b}。",
            f"请为“{h}”选出两幅插图。第一幅是{a}，第二幅是{b}。",
            f"请把{h}写两次，一次用{a}，另一次用{b}。依次画出来。",
        ][sty]
    return [
        f"I need two pictures of {h} for my notes. Start with {a} and finish with {b}.",
        f"Can you look up {h} and put the {a} drawing before the {b} drawing?",
        f"Two samples, please. The first should be {a}, then {b}. The character is {h}.",
        f"Which shapes did {h} take? Show the {a} version, then show its {b} version.",
        f"The sign I am studying is {h}. Could you draw it twice? First {a}, next {b}.",
        f"My example is {h}. Could you print its forms for me? In order, I want {a} and {b}.",
    ][sty]


def roster(book, old):
    known = {z["head"] for z in old["panel"]} | set("馬日山木水火")
    used = {v for z in old["panel"] for v in z["rasters"]}
    used.update(
        p["raster"]
        for h in known
        if h in book.entries
        for p in book.entries[h].pictures
    )
    selected = []
    for h in sorted(book.entries, key=lambda h: c.digest("point-v1/" + h)):
        ps = book.entries[h].pictures
        rasters = {p["raster"] for p in ps}
        if h in known or len(rasters) != len(ps) or len(ps) < 2 or rasters & used:
            continue
        tab = s.prior.table(book, h)
        visible = sorted(p["stage"] for p in ps)
        assert len(tab.rows) == len(visible) == len(set(visible))
        pair = min(
            combinations(visible, 2),
            key=lambda t: c.digest("/".join(("which-v1", h, *t))),
        )
        missing = min(
            set(s.volume.STAGES) - set(visible),
            key=lambda u: c.digest(f"missing-v1/{h}/{u}"),
        )
        pics = {z.field: z.ink.digest for z in tab.rows}
        selected.append(
            dict(
                head=h,
                pair=list(pair),
                missing=missing,
                pictures=pics,
                rasters=sorted(rasters),
            )
        )
        used.update(rasters)
        known.add(h)
        if len(selected) == 96:
            break
    assert len(selected) >= 64
    train = sorted(
        h
        for h, page in book.entries.items()
        if h not in known and not any(p["raster"] in used for p in page.pictures)
    )
    return selected, train


def draw(i, person, lang, order):
    fields = person["pair"]
    if order == "second":
        fields = fields[::-1]
    if order == "absent":
        fields = [fields[0], person["missing"]]
    style = i % 6
    frame_text = frame(lang, style, fields)
    text, first, box = render.printed(frame_text, person["head"])
    _, alt, coords = render.printed(frame_text, person["head"], True)
    second, _ = render.photograph(alt, coords, 1 + (i // 6) % 6)
    out = {"standard": png(first), "serif": png(second)}
    if order != "absent":
        mask = first.copy()
        mask.paste((255, 255, 255), box)
        out["erased"] = png(mask)
    return dict(
        family=i, lang=lang, order=order, fields=fields, style=style, text=text, box=box
    ), out


def main():
    t, b = s.begin("reservation", s.R / "reserve.py", s.R / "render.py")
    book = s.atlas.Atlas()
    old = s.prior.read("reservation", s.PREVIOUS)
    people, train = roster(book, old)
    s.BANK.mkdir()
    rows = []
    for i, p in enumerate(people):
        for lang in ("en", "zh"):
            for order in ("first", "second", "absent"):
                info, images = draw(i, p, lang, order)
                j = len(rows)
                files = {
                    k: c.install(s.BANK / f"{j}-{k}.png", lambda out: out.write(v))
                    for k, v in images.items()
                }
                rows.append(dict(**info, index=j, files=files))
    assert len(set(x["text"] for x in rows)) == len(rows)
    assert not {x["text"] for x in rows} & {x["question"] for x in old["queries"]}
    s.publish(
        "reservation",
        t,
        b,
        people=people,
        train=train,
        keys=s.prior.alphabet(),
        cases=rows,
        counts=Counter(a["order"] for a in rows),
    )


if __name__ == "__main__":
    main()
