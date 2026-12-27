"""Check every visual output against the ordered ink, including misses and stops."""

from collections import Counter
from statistics import median
import sys

import numpy as np
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import reading_edition
from . import study as s, write as w
from .study import c

HITS = "hits.jsonl.gz"
ARMS = ("general", "named", "greedy", "supplied", "rotated", "erased", "serif")
LANG = ("en", "zh")


def marks(folder, out):
    w.verify_files(folder, out)
    if "answer.eqg" not in out["files"]:
        return []
    packet = Carrier.receive(lexicon(), (folder / "answer.eqg").read_bytes())
    assert (
        not packet.corrections
        and reading_edition.printed(packet)[0] == (folder / "answer.png").read_bytes()
    )
    return [g.digest for g in packet.ink.cells]


def check(book, row, q, panel):
    n = row["index"]
    assert n == q["index"] and row["sources"] == q["files"]
    h = panel[q["family"]]["head"]
    page = s.table(book, h)
    expected = [
        next(r.ink.digest for r in page.rows if r.field == f) for f in q["fields"]
    ]
    path = w.OUTPUT / str(n)
    data = c.read(path / "general/reply.json", row["general"])
    images = marks(path / "general", data)
    selected = []
    if data.get("answer"):
        for item in data["answer"]["aligned"]:
            assert (
                images[item["cell"]]
                == item["digest"]
                == data["sheet"]["entries"][item["number"] - 1]["digest"]
            )
            selected.append(item["digest"])
    opened = h == row["title"]
    if opened:
        assert (
            data["sheet"]["title"] == h == data["title"]["text"]
            and data["title"]["valid"]
        )
    general = bool(data.get("complete") and data.get("stop") in c.STOP)
    hits = dict(general=opened and general and selected == expected)
    actions = dict(general=selected)
    for k, r in row["outputs"].items():
        got = marks(path / k, r)
        assert got == r["cells"]
        assert bool(got) == (r["status"] == "complete")
        if got:
            tab = (
                page
                if k in ("supplied", "serif")
                else page.rotated()
                if k == "rotated"
                else s.table(book, row["title"])
            )
            assert got == [tab.rows[i - 1].ink.digest for i in r["rows"]]
        need_title = k in ("named", "greedy")
        hits[k] = bool((opened or not need_title) and got == expected)
        actions[k] = got
    hits["erased"] = row["erased"]["cells"] == expected
    actions["erased"] = row["erased"]["cells"]
    removed = [
        (page.rows[i].ink.digest, r["cells"]) for i, r in enumerate(row["removed"])
    ]
    assert len(removed) == len(page.rows)
    assert all(d not in returned for d, returned in removed)
    assert all(not returned for d, returned in removed if d in actions["supplied"])
    record = dict(
        index=n,
        heading=h,
        language=q["lang"],
        family=q["family"],
        style=q["style"],
        reverse=q["reverse"],
        expected=expected,
        opened=opened,
        heading_read=row["title"],
        closed=general,
        actions=actions,
        hits=hits,
        named_stop=row["outputs"]["named"]["status"],
        reading=row["sequences"]["primary"],
        withheld=sum(bool(returned) for d, returned in removed if d in expected),
        invariant=(
            row["outputs"]["supplied"]["files"] == row["outputs"]["rotated"]["files"]
        ),
        seconds=row["binding_s"],
        general_s=row["general_s"],
    )
    assert set(hits) == set(ARMS)
    return record


def evaluate(graded):
    size = len(graded) // 4
    ix = np.random.default_rng(s.SEED).integers(size, size=(10000, size))
    by_lang = {}
    for lang in LANG:
        rows = [x for x in graded if x["language"] == lang]
        assert [(q["family"], q["reverse"]) for q in rows] == [
            (i, r) for i in range(size) for r in (False, True)
        ]
        both = {
            k: np.array([int(r["hits"][k]) for r in rows]).reshape(-1, 2).min(1)
            for k in ARMS
        }

        def dif(k, j):
            delta = both[k] - both[j]
            return dict(
                estimate=float(delta.mean()),
                interval=np.quantile(delta[ix].mean(1), [0.025, 0.975]).tolist(),
                gains=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
            )

        outcomes = {}
        for k in ARMS:
            outcomes[k] = dict(
                both=int(both[k].sum()),
                hits=sum(int(r["hits"][k]) for r in rows),
                reversed=sum(r["actions"][k] == r["expected"][::-1] for r in rows),
                issued=sum(bool(r["actions"][k]) for r in rows),
            )
        by_lang[lang] = dict(
            scores=outcomes,
            opening=sum(r["opened"] for r in rows),
            general_closed=sum(r["closed"] for r in rows),
            both_open=sum(
                a["opened"] and b["opened"] for a, b in zip(rows[::2], rows[1::2])
            ),
            named_status=dict(Counter(x["named_stop"] for x in rows)),
            contrast=dif("named", "general"),
            alignment=dif("named", "greedy"),
            withheld=sum(x["withheld"] for x in rows),
        )
    stable = sum(r["invariant"] for r in graded)
    blank = sum(bool(r["actions"]["erased"]) for r in graded)
    capable = bool(
        stable == len(graded)
        and blank == 0
        and all(
            x["scores"]["supplied"]["both"] >= 0.75 * size for x in by_lang.values()
        )
    )
    better = all(x["contrast"]["interval"][0] > 0 for x in by_lang.values())
    return dict(
        families=size,
        observations=len(graded),
        input=sum(x["opened"] for x in graded),
        erased_nonempty=blank,
        invariant=stable,
        languages=by_lang,
        eligible=capable,
        improvement=better,
        median_copy_s=median(x["seconds"] for x in graded),
        median_general_s=median(x["general_s"] for x in graded if x["general_s"] is not None),
    )


def main(pin):
    t, b = s.begin("result", s.R / "grade.py", s.path("answers"))
    d = s.read("answers", pin)
    panel = s.read(
        "reservation", s.read("data", s.read("fit", d["fit"])["data"])["reservation"]
    )
    book = s.atlas.Atlas()
    records = [
        check(book, r, q, panel["panel"])
        for r, q in zip(c.consume(w.TRACE, d["rows"]), panel["queries"], strict=True)
    ]
    body = evaluate(records)
    test = c.read(w.OUTPUT / "horse/reply.json", d["horse"])
    bits = marks(w.OUTPUT / "horse", test)
    tab = s.table(book, "馬")
    exact = [
        next(r.ink.digest for r in tab.rows if r.field == f)
        for f in ("oracle", "bronze")
    ]
    echo = None
    if d["echo"]:
        e = c.read(w.OUTPUT / "echo/reply.json", d["echo"])
        marks(w.OUTPUT / "echo", e)
        assert (w.OUTPUT / "echo/source/page/glyphs.eqg").read_bytes() == (
            w.OUTPUT / "horse/answer.eqg"
        ).read_bytes()
        echo = dict(text=e["text"], stop=e["stop"])
    worked = dict(
        exact=bits == exact,
        status=test["status"],
        sheet=(test.get("sheet") or {}).get("title"),
        expected=exact,
        received=bits,
        echo=echo,
    )
    s.publish(
        "result",
        t,
        b,
        answers=pin,
        hits=c.rows(s.A / HITS, records),
        example=worked,
        **body,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
