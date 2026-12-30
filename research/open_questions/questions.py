"""Project the fixed roster to requests and unlabelled pictures before asking the models."""

from collections import Counter
from hashlib import sha256
import gzip
import json
import sys
from zipfile import ZipFile, ZipInfo

from research.reading_confirmation import reserve as fonts
from . import study as s
from .study import c

ROWS = "requests.jsonl.gz"
PICS = "faces.zip"
FILES = (
    s.R / "questions.py",
    "research/answer_transfer/printer.py",
    "research/reading_confirmation/reserve.py",
    "research/visual_reading/reserve.py",
)


def records():
    assert s.FILE.stat().st_size == 11903948
    with gzip.open(c.check(s.FILE, s.ARCHIVE), "rb") as fd:
        for row in fd:
            yield json.loads(row)


def key(entry):
    assert isinstance(entry, int) and not isinstance(entry, bool)
    return sha256(("free-question/v1/" + str(entry)).encode()).hexdigest()


def project(original):
    selected = {}
    counts = Counter()
    for r in original:
        k = r["example_id"]
        counts["rows"] += 1
        refs = r.get("answers", {}).get("en") or [{}]
        category = refs[0].get("type")
        if category not in s.CLASSES:
            counts["unselected_type"] += 1
            continue
        q = [r.get("queries", {}).get(lang) for lang in s.LANGS]
        if not all(isinstance(text, str) and 1 <= len(text) <= 192 for text in q):
            counts["length"] += 1
            continue
        row = dict(id=k, digest=key(k), category=category, variants=q)
        if k in selected:
            assert selected[k] == row
            counts["duplicate"] += 1
            continue
        selected[k] = row
        counts["eligible"] += 1
    best = sorted(selected.values(), key=lambda x: (x["digest"], x["id"]))
    return dict(counts), best[: s.SIZE]


def picture(press, value):
    if not press.supports(value):
        return None
    page, mapping = press.print(value)
    assert len(mapping) == len(value)
    return fonts.old.encode(page, "clean")


def build(questions, press, fd):
    out = []
    have = set()
    with ZipFile(fd, "w") as pack:
        for i, d in enumerate(questions):
            for j, (value, lang) in enumerate(zip(d["variants"], s.LANGS, strict=True)):
                image = picture(press[lang[:2]], value)
                address = c.digest(image) if image is not None else None
                if address is not None and address not in have:
                    have.add(address)
                    pack.writestr(ZipInfo(address), image)
                n = 3 * i + j
                shift = n % 4
                out.append(
                    dict(
                        group=i,
                        ordinal=n,
                        lang=lang,
                        id=d["id"],
                        category=d["category"],
                        digest=d["digest"],
                        question=value,
                        photo=address,
                        arm_order=list(s.ARMS[shift:] + s.ARMS[:shift]),
                    )
                )
    return out


def read(pin, *, reproduce=False):
    v = s.read("questions", pin)
    assert v["archive"] == s.ARCHIVE
    requests = list(s.rows(v, ROWS))
    assert len(requests) == s.SIZE * 3
    with ZipFile(s.file(v, PICS)) as pics:
        assert set(pics.namelist()) == {r["photo"] for r in requests if r["photo"]}
        if reproduce:
            press = {k: fonts.printer(k, "sans") for k in ("en", "zh")}
        for i, r in enumerate(requests):
            tag = r["photo"]
            img = pics.read(tag) if tag else None
            assert (img is None and tag is None) or c.digest(img) == tag
            if reproduce:
                assert img == picture(press[r["lang"][:2]], r["question"])
            assert (
                r["ordinal"] == i
                and r["group"] == i // 3
                and r["lang"] == s.LANGS[i % 3]
            )
            k = i % 4
            assert r["arm_order"] == list(s.ARMS[k:] + s.ARMS[:k]) and r[
                "digest"
            ] == key(r["id"])
    assert len(set(r["id"] for r in requests)) == s.SIZE
    return requests, s.file(v, PICS)


def main(pin):
    press = {k: fonts.printer(k, "sans") for k in ("en", "zh")}
    t, b = s.begin("questions", *FILES)
    assert pin == s.PLAN
    counts, best = project(records())
    assert len(best) == s.SIZE
    rows = []

    def write(fd):
        rows.extend(build(best, press, fd))

    files = {PICS: c.install(s.W / PICS, write), ROWS: c.rows(s.W / ROWS, rows)}
    assert list(s.rows(dict(files=files), ROWS)) == rows
    levels = Counter(x["category"] for x in best)
    requests = {lang: [x for x in rows if x["lang"] == lang] for lang in s.LANGS}
    screen = {
        k: dict(
            shortest=min(len(r["question"]) for r in v),
            longest=max(len(r["question"]) for r in v),
            distinct=len(set(r["question"] for r in v)),
            printable=sum(bool(r["photo"]) for r in v),
            pictures=len({r["photo"] for r in v if r["photo"]}),
        )
        for k, v in requests.items()
    }
    s.finish(
        "questions",
        t,
        b,
        archive=s.ARCHIVE,
        source_counts=counts,
        groups=len(best),
        classes=dict(levels),
        same_chinese=sum(r["variants"][1] == r["variants"][2] for r in best),
        variants=screen,
        files=files,
        fonts={k: c.sha(obj.path) for k, obj in press.items()},
        observations=len(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
