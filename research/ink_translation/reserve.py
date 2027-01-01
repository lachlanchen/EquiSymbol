"""Hold back the entire evaluation edition. Only addresses and screen counts leave."""

from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import orjson
from PIL import Image

from equisymbol.ink_translation import addresses as a
from research.open_reading import reserve as parent
from . import course, book, study as s
from .study import c

PRINTS = "typeset.zip"
ROWS = "enrolled.jsonl.gz"
WIDE = "untitled.jsonl.gz"
SALT = "inkbridge:20270102:"


def chunks(text):
    for i in range(len(text) - 47):
        yield text[i : i + 48]


def blank():
    return defaultdict(set)


def candidates(table, tally):
    blocked_src, blocked_tgt, grams = blank(), blank(), blank()
    raw = []
    path = c.check(s.WIN, s.LABELS)
    editions = set()
    with path.open("rb") as f:
        for ordinal, line in enumerate(f):
            x = orjson.loads(line)
            tally["offered"] += 1
            group = x["document_id"]
            key = x["segment_id"]
            editions.add(group)
            word = a.printed(x["source"])
            if x["domain"] == "canary" or x["is_bad_source"]:
                tally["source_flag"] += 1
                continue
            if not (16 <= len(word) <= 240 and course.EN.search(word)):
                tally["length_or_script"] += 1
                continue
            if not word.isascii() or not word.isprintable():
                tally["unsupported"] += 1
                continue
            runs, _ = table.encode(word.encode())
            if len(runs) > a.MAX_RUN:
                tally["runs"] += 1
                continue
            first, second = course.paired(word, a.destination(x["target"]))
            assert first and second
            items = dict(
                group=c.digest(group),
                key=key,
                lang=x["lp"],
                source=c.digest(x["source"]),
                prompt=word,
                ordinal=ordinal,
                target=c.digest(x["target"]),
                domain=x["domain"],
                order=c.digest(SALT + str(key)),
            )
            assert items["lang"].replace("_", "-").lower() == "en-zh-cn"
            raw.append(items)
            blocked_src[first].add(key)
            blocked_tgt[second].add(key)
            for cut in chunks(first):
                grams[cut].add(key)
    assert len(raw) == len(set(x["key"] for x in raw))
    tally["documents_offered"] = len(editions)
    return raw, blocked_src, blocked_tgt, grams


def screen(course_doc, table, alphabet, tally):
    raw, x, y, z = candidates(table, tally)
    left, right, span = set(), set(), set()
    # Decode the exact two arrays used by the optimizer, including calibration.
    records = course.open_data(course_doc)
    assert len(records) == course_doc["retained"]
    for i, line in enumerate(records):
        en, _, zh = map(int, line["meta"][:3])
        clean = line["clean"][:en].tolist()
        labels = line["reply"][: zh - 1].tolist()
        src, target = course.paired(
            table.unpack(clean).decode("ascii"),
            "".join(map(alphabet.names.__getitem__, labels)),
        )
        if src in x:
            left.update(x[src])
        if target in y:
            right.update(y[target])
        for phrase in chunks(src):
            if phrase in z:
                span.update(z[phrase])
        if i % 200000 == 0:
            print("screened", i, flush=True)
    tally.update(
        dict(
            input_hits=len(left),
            reference_hits=len(right),
            substring_hits=len(span),
            blocked=len(left | right | span),
            checked=len(records),
        )
    )
    permitted = []
    entered = set()
    for row in sorted(raw, key=lambda x: x["order"]):
        if row["key"] in left | right | span:
            continue
        text = course.norm(row["prompt"])
        if text in entered:
            tally["duplicate"] += 1
            continue
        entered.add(text)
        permitted.append(row)
    return permitted


def select(roster):
    documents = Counter()
    for x in roster:
        if documents[x["group"]] < 8:
            documents[x["group"]] += 1
            yield x


def donors(rows):
    if len(set(x["group"] for x in rows)) < 2:
        return {}
    return {
        q["key"]: next(
            r["key"] for r in rows[i + 1 :] + rows[:i] if q["group"] != r["group"]
        )
        for i, q in enumerate(rows)
    }


def photos(rows, fp):
    swap = donors(rows)
    seen = set()
    with ZipFile(fp, "w", compression=ZIP_STORED) as archive:
        for x in rows:
            data = parent.print_page(x["prompt"], "en")
            key = c.digest(data)
            assert key not in seen
            seen.add(key)
            with Image.open(BytesIO(data)) as image:
                assert image.mode == "L" and image.width * image.height <= 16_000_000
                x.update(
                    photo=key,
                    width=image.width,
                    height=image.height,
                    donor=swap[x["key"]],
                )
            archive.writestr(ZipInfo(key + ".png"), data)


def counts(rows):
    domain = Counter(x["domain"] for x in rows)
    return dict(
        segments=len(rows),
        documents=len(set(x["group"] for x in rows)),
        domain=dict(domain),
    )


def share(rows):
    return [
        {
            k: v
            for k, v in x.items()
            if k not in ("prompt", "key", "ordinal", "donor", "source", "target")
        }
        for x in rows
    ]


def main(pin):
    t, b = s.begin(
        "reservation",
        s.R / "reserve.py",
        s.R / "course.py",
        s.R / "book.py",
        parent.s.R / "reserve.py",
        *(Path(f[0]) for f in parent.FACES.values()),
        c.check(s.path("course"), pin),
    )
    course_doc = s.read("course", pin)
    spec = c.read(s.file(s.read("book", course_doc["book"]), book.FILE))
    table, alphabet = a.Runs(spec["runs"]), a.Surface(spec["grid"])
    census = Counter()
    allowed = screen(course_doc, table, alphabet, census)
    rows = [x.copy() for x in select(allowed)]
    print(dict(census), counts(allowed), counts(rows), flush=True)
    files = {
        WIDE: c.rows(s.W / WIDE, allowed),
        PRINTS: c.install(s.W / PRINTS, lambda f: photos(rows, f)),
        ROWS: c.rows(s.W / ROWS, rows),
    }
    s.finish(
        "reservation",
        t,
        b,
        course=pin,
        labels=s.LABELS,
        images=s.IMAGES,
        census=dict(census),
        available=counts(allowed),
        typeset=counts(rows),
        cases=share(rows),
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
