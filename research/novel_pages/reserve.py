"""Source admission and private reference partition, before opening a model."""

from collections import Counter
import hashlib
from itertools import combinations
import re
import importlib.util

from equisymbol.visual_dialogue import answer_extent as ex, ink
from research.visual_dialogue import common as c
from research.twin_print import draw, pairs
from research.ink_prediction import study as inkplan
from . import study as s

GATE = s.HERE / "scripts/span_reservation.py"
URL = "https://raw.githubusercontent.com/sharejing/BiPaR/f6f01ee166871bf8a9b47afeb5f418f48bc61815/Monolingual/ZH/Monolingual_ZH_test.json"


def get():
    if not s.TRIAL.exists():
        from urllib.request import urlopen

        with urlopen(URL, timeout=80) as f:
            raw = f.read(757845)
        assert len(raw) == 757844
        if c.digest(raw) != s.SOURCE:
            raise ValueError("Unexpected public source")
        c.install(s.TRIAL, lambda stream: stream.write(raw))
    raw = c.check(s.TRIAL, s.SOURCE).read_bytes()
    assert len(raw) == 757844
    assert (
        hashlib.sha1(b"blob 757844\0" + raw).hexdigest()
        == "2f5f0c0175f2cd0ceffa17ae192a237071b2df07"
    )
    books = c.orjson.loads(raw)["data"]
    assert (
        len(books) == 375
        and sum(len(p["qas"]) for b in books for p in b["paragraphs"]) == 1500
    )
    return books


def guard():
    c.check(GATE, "f5d54721c11c3529d59e63ec39f05d0523d0de094d9a24562e68cb7d55a7ae9c")
    spec = importlib.util.spec_from_file_location("guard", GATE)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    return g.reservation()


def normal(x):
    return "".join(c.normalize(x).split())


def archived():
    for sect, code in s.OLD.items():
        yield c.read(s.HERE / "data/raw/bipar" / f"Monolingual_ZH_{sect}.json", code)
    for k, h in pairs.FILES.items():
        yield c.read(pairs.ORIGINAL / f"cmrc2018_{k}.json", h)


def rights(q, paragraph):
    # Preserve all addresses, including repeated rater wordings.
    keep = []
    for i, r in enumerate(q["answers"]):
        v, at = r["text"], r["answer_start"]
        if (
            0 <= at
            and 0 < len("".join(v.split())) <= 128
            and paragraph[at : at + len(v)] == v
        ):
            keep.append(dict(text=v, start=at, stop=at + len(v), alternative=i))
    return keep


def disjoint(u, v):
    return any(
        (a["stop"] <= b["start"] or b["stop"] <= a["start"])
        and "".join(a["text"].split()) != "".join(b["text"].split())
        for a in u
        for b in v
    )


def rank(page):
    return c.digest("volume-1261227\n" + page)


def printed(p, q, layout, kind):
    page = draw.page(p, q, layout)
    # Keep the advance of a removed mark to avoid moving anything later on the page.
    if kind not in ("normal", "no_passage", "no_question"):
        raise ValueError(kind)
    if kind != "normal":
        x = y = 0
        for label, part in (
            (None, "資料："),
            ("no_passage", p),
            (None, "\n問題："),
            ("no_question", q),
            (None, "\n回答："),
        ):
            for mark in part:
                cell = draw.tile(mark, layout)
                if x + cell.width > 1024:
                    x = 0
                    y += 32
                if label == kind:
                    page.paste((255, 255, 255), (x, y, x + cell.width, y + 32))
                x += cell.width
        assert y + 32 == page.height
    return page


def photos(p, q):
    prints = {}
    for layout in draw.LAYOUTS:
        images = {}
        for cond in ("normal", "no_passage", "no_question"):
            x = printed(p, q, layout, cond)
            y = ex.sheet(x)
            assert all(z.width % 32 == z.height % 32 == 0 for z in [x, y])
            if max(z.width * z.height for z in (x, y)) > ex.PAGE * 1024:
                raise ValueError("too big")
            images[cond] = [ink.visual_hash(z) for z in (x, y)]
        assert len({row[0] for row in images.values()}) == 3
        prints[layout] = images
    return prints


def screen(rows):
    fields = set()
    tally = Counter()
    for part in archived():
        for member in part["data"]:
            for paragraph in member["paragraphs"]:
                fields.add(normal(paragraph["context"]))
                fields.update(normal(q["question"]) for q in paragraph["qas"])
    course = c.read(c.E / "training.json", inkplan.TRAIN)
    for r in c.consume(c.W / "training.jsonl.gz", course["training"]):
        for key in ("page", "question"):
            if isinstance(r.get(key), str):
                v = r[key]
                for text in [
                    v,
                    v.removeprefix(c.COPY["zh"]),
                    v.removeprefix(c.COPY["en"]),
                ]:
                    fields.add(normal(text))
        tally["course"] += 1
    assert tally["course"] == 32768
    needed = {
        v
        for b in rows
        for p in b["paragraphs"]
        for v in pairs.wordsplit(normal(p["context"]))
    }
    matches = {v for f in fields for v in pairs.wordsplit(f) if v in needed}
    tally.update(blocked_48=len(matches), prior_fields=len(fields))
    return fields, matches, tally


def choose(rows, fields, blocked, gate, cap=192):
    pages = Counter()
    questions = Counter()
    books = Counter()
    mixed = []
    for i, t in enumerate(rows):
        for j, p in enumerate(t["paragraphs"]):
            mixed.append((rank(p["context"]), i, j, p))
    seen = set()
    whole = set()
    asked = set()
    selected = []
    keys = []
    for key, i, j, p in sorted(mixed):
        page = p["context"]
        clean = normal(page)
        spans = set(pairs.wordsplit(clean))
        if not clean or clean in fields or spans & blocked:
            pages["overlap"] += 1
            continue
        if gate.overlaps(page):
            pages["reserved"] += 1
            continue
        if clean in whole or seen & spans:
            pages["repeat_passage"] += 1
            continue
        options = []
        for k, q in enumerate(p["qas"]):
            qq = q["question"]
            phrase = normal(qq)
            if not phrase or phrase in fields or phrase in asked:
                questions["duplicate"] += 1
                continue
            spans_q = rights(q, page)
            if not spans_q:
                questions["no_reference"] += 1
                continue
            try:
                # Do not send source typography or reference content to a text model.
                marks = photos(page, qq)
            except ValueError:
                questions["not_printable"] += 1
                continue
            questions["possible"] += 1
            options.append(
                (dict(k=k, question=qq, publisher=q["id"], hashes=marks), spans_q)
            )
        pair = next(
            (
                (a, b)
                for a, b in combinations(options, 2)
                if normal(a[0]["question"]) != normal(b[0]["question"])
                and disjoint(a[1], b[1])
            ),
            None,
        )
        if pair is None:
            pages["no_pair"] += 1
            continue
        if len(selected) >= cap:
            pages["excess"] += 1
            continue
        pages["included"] += 1
        name = re.sub("_[0-9]+$", "", rows[i]["title"])
        books[name] += 1
        idx = len(selected)
        whole.add(clean)
        seen.update(spans)
        asked.update(normal(a["question"]) for a, b in pair)
        selected.append(
            dict(
                article=idx,
                publisher=[i, j],
                edition=name,
                id=key,
                passage=page,
                prompts=[a for a, _ in pair],
            )
        )
        keys.append(
            dict(
                id=key,
                article=idx,
                edition=name,
                addresses=[
                    dict(k=a["k"], publisher=a["publisher"], gold=b) for a, b in pair
                ],
            )
        )
        if idx % 48 == 0:
            print("retained", idx + 1, flush=True)
    assert sum(pages.values()) == len(mixed)
    return selected, keys, dict(passages=pages, questions=questions, books=books)


def main():
    tick = s.begin("reserve")
    rows = get()
    fields, blocked, tally = screen(rows)
    selection, ref, totals = choose(rows, fields, blocked, guard())
    b = s.bind(
        s.R / "reserve.py", "research/twin_print/pairs.py", c.E / "training.json"
    )
    assert len(selection) == len(ref)
    assert len({r["id"] for r in selection}) == len(ref)
    hashes = dict(
        questions=c.rows(s.QUESTIONS, selection), references=c.rows(s.GOLD, ref)
    )
    print("accepted", len(selection), totals, flush=True)
    s.publish(
        "reserve",
        tick,
        b,
        materials=dict(
            url=URL,
            git_blob="2f5f0c0175f2cd0ceffa17ae192a237071b2df07",
            sha256=s.SOURCE,
            training=inkplan.TRAIN,
            cmrc=pairs.FILES,
            former=s.OLD,
            reservation=c.sha(GATE),
        ),
        admitted=len(selection) >= 64,
        panels=len(selection),
        files=hashes,
        screen=tally,
        **totals,
    )


if __name__ == "__main__":
    main()
