"""Recover evaluation partners, article addresses, ordered fields and photographs."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import sys

from PIL import ImageChops
from radial.stream_folio import png
from equisymbol.visual_dialogue import ink
from . import study as s
from .study import p, c


def rank(*args):
    return sha256("/".join(args).encode()).hexdigest()


def main(pin):
    t, b = s.begin(
        "reproduction",
        s.R / "reproduce.py",
        s.path("reservation"),
        p.prior.path("reservation"),
    )
    d = s.read("reservation", pin)
    old = p.read("reservation", s.PREVIOUS)
    first = p.prior.read("reservation", p.PREVIOUS)
    page = p.atlas.Atlas()
    seen = set("馬日山木水火") | {e["head"] for e in old["people"] + first["panel"]}
    keys = {h: {r["stage"] for r in v.pictures} for h, v in page.entries.items()}
    art = {h: {r["raster"] for r in v.pictures} for h, v in page.entries.items()}
    denied = set().union(*(art[h] for h in seen if h in art))
    inventory = sorted(
        (rank("subject-v1", h), h)
        for h, v in art.items()
        if len(page.entries[h].pictures) == len(v) >= 2
    )
    selected = 0
    eligible = {}
    for u, (_, a) in enumerate(inventory):
        if a in seen or denied & art[a]:
            continue
        for _, z in inventory[u + 1 :]:
            common = sorted(keys[a] & keys[z])
            if len(common) < 2 or z in seen or art[z] & (denied | art[a]):
                continue
            g = d["groups"][selected]
            assert g["group"] == selected
            assert [y["head"] for y in g["members"]] == [a, z]
            assert (
                g["pair"]
                == min(
                    (rank("requested-v1", a, z, f1, f2), [f1, f2])
                    for f1, f2 in combinations(common, 2)
                )[1]
            )
            for person in g["members"]:
                h = person["head"]
                assert person["rank"] == rank("subject-v1", h)
                assert (
                    person["missing"]
                    == min(
                        (rank("not-shown-v1", h, k), k)
                        for k in p.volume.STAGES
                        if k not in keys[h]
                    )[1]
                )
                assert set(person["rasters"]) == art[h] and person["pictures"] == {
                    item.field: item.ink.digest for item in p.prior.table(page, h).rows
                }
                denied |= art[h]
                seen.add(h)
                eligible[h] = selected
            selected += 1
            break
        if selected == 48:
            break
    assert 32 <= selected == len(d["groups"]) <= 48
    assert (
        sorted(h for h, v in art.items() if h not in seen and v.isdisjoint(denied))
        == d["train"]
    )
    assert d["keys"] == p.prior.alphabet()
    counter = Counter()
    twins = {}
    for i, row in enumerate(d["cases"]):
        ix, r = divmod(i, 12)
        j, k = divmod(r, 6)
        lang, choice = divmod(k, 3)
        name = ("en", "zh")[lang]
        group = d["groups"][ix]
        member = group["members"][j]
        head = member["head"]
        a, z = group["pair"]
        fields = ([a, z], [z, a], [a, member["missing"]])[choice]
        assert row["fields"] == fields and row["text"] == row["stem"].replace("○", head)
        assert row["order"] == ("first", "second", "absent")[choice]
        assert (i, ix, j, ix * 2 + j, name, ix % 12) == tuple(
            row[k] for k in ("index", "group", "member", "family", "lang", "style")
        )
        X, Y = (p.volume.STAGES[k].rsplit(" ", 1)[lang] for k in fields)
        assert 0 <= row["stem"].index(X) < row["stem"].index(Y)
        damage = 1 + (ix // 12 + ix % 12) % 6
        assert damage == row["damage"]
        plain = ink.snapshot(row["text"])
        images = {
            "standard": plain,
            "serif": ink.snapshot(row["text"], serif=True, damage=damage),
        }
        box = tuple(row["box"])
        g = ink.letter(head)
        assert (
            ink.shape(g.width, g.height, g.rgba)[0].tobytes()
            == plain.crop(box).tobytes()
        )
        if choice < 2:
            blank = plain.copy()
            blank.paste("white", box)
            assert ImageChops.difference(plain, blank).getbbox()
            images["erased"] = blank
            token = (ix, name, choice)
            if j:
                partner, where = twins[token]
                assert partner == plain.size and where == box
                previous = d["cases"][i - 6]
                assert (
                    previous["files"]["erased"] == row["files"]["erased"]
                    and previous["files"]["standard"] != row["files"]["standard"]
                )
            else:
                twins[token] = (plain.size, box)
        assert set(row["files"]) == set(images)
        for k, img in images.items():
            assert (
                png(img) == c.check(s.B / f"{i}-{k}.png", row["files"][k]).read_bytes()
            )
            counter[k] += 1
    assert (
        len(d["cases"]) == selected * 12
        and len(twins) == selected * 4
        and sum(counter.values()) == d["photos"] == selected * 32
    )
    s.publish(
        "reproduction",
        t,
        b,
        reservation=pin,
        subjects=len(eligible),
        groups=selected,
        views=counter,
        erasure_comparisons=len(twins),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
