"""Check photographed paragraphs and literal answer positions before inference."""

import sys
from PIL import Image
from . import study as s, capture as cap
from .study import c, book
from research.open_reading import reserve, corpus as d

ORIGINAL = "da0459f822b4b130094c57529317cea0242ac0f753a75a3288c23ae7aa4d1633"
ADDRESS = "6056c80194a3e8ae0fabe1b8875e3b56005357f409c83f2628449fdc9f1cfb44"
CAPTURE = "b60fe4c1f98a01bd88108c8664759cbef5a7aae2fd52341d393706eee7ad768e"
REFERENCES = "886f37f2820da18e2ac564466b0aaa7a402c07619677454322d5aa708d58e30d"


def check_pair(answers, key, source):
    pair = sorted([x for x in answers if x["id"] == key], key=lambda x: x["side"])
    assert [x["side"] for x in pair] == [0, 1]
    assert len({d.signature(x["question"]) for x in pair}) == 2
    targets = []
    for x in pair:
        assert x["answers"] and all(a and a in source for a in x["answers"])
        targets.append({d.signature(a) for a in x["answers"]})
    assert not targets[0] & targets[1]
    return pair


def main(expected):
    t, b = s.begin(
        "reservation",
        s.R / "reserve.py",
        book.R / "reserve.py",
        book.R / "corpus.py",
        c.check(s.R / "capture.py", CAPTURE),
        c.check(s.R / "initial.json", ORIGINAL),
        c.check(cap.PLAN, ADDRESS),
    )
    assert expected == REFERENCES
    assert cap.W == s.W and cap.LANGUAGES == s.LANGS
    plan = c.read(cap.PLAN, ADDRESS)
    initial = c.read(s.R / "initial.json", ORIGINAL)
    assert len(initial) == len(plan) == 8
    alt = c.read(s.W / "references.json", expected)
    assert len(alt) == 48
    overlap, _, seen = reserve.screen()
    rows = []
    leakage = []
    for i, row in enumerate(plan):
        page = row["page"]
        before = initial[i]
        assert all(row[k] == before[k] for k in ["url", "page", "expand"])
        changed = page in ("heritage", "railway")
        assert changed == (before != row)
        for lang in s.LANGS:
            key = page + "-" + lang
            addr = ADDRESS if changed else ORIGINAL
            file = s.W / (key + ".json")
            capture = c.sha(file)
            item = c.read(file, capture)
            a = item["region"]
            assert item["address_file"] == addr and item["program"] == CAPTURE
            assert (item["key"], item["url"], item["lang"], item["page"]) == (
                key,
                cap.url(row, lang),
                lang,
                page,
            )
            assert (
                a["visible"] and cap.digest(a["text"]) == row["normalized_sha256"][lang]
            )
            image = c.check(s.W / (key + ".png"), item["file"])
            with Image.open(image) as im:
                assert im.format == "PNG" and list(im.size) == item["size"] == [
                    2 * item["clip"][k] for k in ["width", "height"]
                ]
                im.verify()
            pair = check_pair(alt, key, a["text"])
            if overlap.matches(d.signature(a["text"])):
                leakage.append([key, "paragraph"])
            for x in pair:
                q = d.signature(x["question"])
                if q in seen or overlap.matches(q):
                    leakage.append([key, "question", x["side"]])
            rec = {
                k: item[k]
                for k in (
                    "url",
                    "file",
                    "page",
                    "size",
                    "lang",
                    "original",
                    "events",
                    "chromium",
                    "index",
                    "clip",
                    "address_file",
                )
            }
            rec.update(
                id=key,
                capture=capture,
                source_hash=cap.digest(a["text"]),
                characters=len(a["text"]),
                queries=[x["question"] for x in pair],
                alternatives=[len(x["answers"]) for x in pair],
                typeface=a["face"],
                font_size=a["size"],
                donor=plan[(i + 1) % len(plan)]["page"] + "-" + lang,
            )
            rows.append(rec)
    assert len({x["id"] for x in rows}) == len({x["file"] for x in rows}) == 24
    assert {x["id"] for x in rows} == {x["donor"] for x in rows}
    assert all(x["id"] != x["donor"] for x in rows)
    logs = c.pins([s.W / ("capture-" + n + ".log") for n in ("a", "b")])
    s.finish(
        "reservation",
        t,
        b,
        sources=rows,
        references=expected,
        capture_logs=logs,
        training={lang: d.FILES[lang]["train"][1] for lang in ("en", "zh")},
        matching_questions_or_runs=leakage,
        checked_visually=24,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
