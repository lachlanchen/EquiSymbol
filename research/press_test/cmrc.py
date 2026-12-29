"""One process per phase. Keep dataset identities separate and reuse the two readers."""

from collections import Counter
from contextlib import contextmanager
from itertools import combinations
from zipfile import ZipFile
import sys

from . import study as s, reserve as base, typeset
from .study import c


PAPER = "press-cmrc"
RULE = "05d7104d4cc08c00f7b58bfeff3e413f2c5b66b3a90237bd4512c66f7d10d42b"
DRCD = "5a257433b4511ffa372557302066429850bf62d842ab830016391f108d500489"


@contextmanager
def edition():
    """Bind both the public and private directory to this experiment for the entire phase."""
    if s.A.name != "press-test":
        raise ValueError("Cannot nest source collections")
    old = s.A, s.W, s.DEV, s.TRAIN, s.CHECKS, s.PROTOCOL
    raw = s.DRCD.parent / "cmrc2018"
    report = s.read("reservation", DRCD)
    if report["admitted"] or report["paragraphs"] != 27:
        raise ValueError("Unexpected DRCD admission")
    fixed = {
        s.path("reservation"): DRCD,
        s.A / "protocol.md": s.PROTOCOL,
        s.GUARD: s.CHECKS[s.GUARD],
        s.SERIF: s.CHECKS[s.SERIF],
    }
    try:
        s.DEV, s.TRAIN = raw / "cmrc2018_dev.json", raw / "cmrc2018_train.json"
        s.CHECKS = {
            **fixed,
            s.DEV: "e9ff74231f05c230c6fa88b84441ee334d97234cbb610991cd94b82db00c7f1f",
            s.TRAIN: "5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212",
        }
        for name in ("cmrc.py", "reserve.py"):
            path = s.R / name
            s.CHECKS[path] = c.sha(path)
        s.A, s.W, s.PROTOCOL = c.BASE / PAPER, c.HOME / PAPER, RULE
        yield s
    finally:
        s.A, s.W, s.DEV, s.TRAIN, s.CHECKS, s.PROTOCOL = old


def enroll():
    scope = base.guard()
    guard = scope.reservation()
    norm = scope.normalized
    dev = c.read(s.DEV)["data"]
    safe = {p["id"]: p for p in guard.filter_development(dev)}
    assert len({p["id"] for a in dev for p in a["paragraphs"]}) == sum(
        len(a["paragraphs"]) for a in dev
    )
    windows = set(t for p in safe.values() for t in base.grams(norm(p["context"])))
    common, head, unavailable = set(), set(), set()
    for article in c.read(s.TRAIN)["data"]:
        head.add(norm(article["title"]))
        for p in article["paragraphs"]:
            common.update(w for w in base.grams(norm(p["context"])) if w in windows)
            unavailable.update(norm(item["question"]) for item in p["qas"])
    counts = Counter(
        articles=len(dev),
        guard_pass=len(safe),
        headings=len(head),
        train_questions=len(unavailable),
        train_64grams=len(common),
    )
    seen = set()
    chosen = []
    for a in sorted(dev, key=lambda v: c.digest("press/cmrc/1/" + str(v["id"]))):
        title = norm(a["title"])
        if not title or title in head or a["id"] in guard.by_paragraph.values():
            counts["heading"] += 1
            continue
        for p in a["paragraphs"]:
            raw = p["context"]
            if p["id"] not in safe or not 128 <= len(raw) <= 448:
                continue
            clean = norm(raw)
            if not clean or clean in seen or not common.isdisjoint(base.grams(clean)):
                counts["repeat"] += 1
                continue
            ok = [
                r
                for row in p["qas"]
                if (r := base.question(raw, row, norm, unavailable))
            ]
            pair = next((w for w in combinations(ok, 2) if base.holds(*w)), None)
            if pair is None or not typeset.printable(raw):
                counts["pair_or_type"] += 1
                continue
            chosen.append((a, p, pair))
            seen.add(clean)
            head.add(title)
            unavailable.update(v["question"] for v in pair)
            break
        if len(chosen) == s.LIMIT:
            break
    assert len({norm(a["title"]) for a, p, q in chosen}) == len(seen) == len(chosen)
    assert len({v["id"] for a, p, pair in chosen for v in pair}) == len(chosen) * 2
    assert (
        len({v["question"] for a, p, pair in chosen for v in pair}) == len(chosen) * 2
    )
    return chosen, counts, scope.POOL.parent / "report.json"


def reserve():
    t, b = s.begin(
        "reservation",
        s.R / "typeset.py",
        "equisymbol/reading_on/lens.py",
        "equisymbol/ink_span/surface.py",
        "research/twin_print/draw.py",
        "equisymbol/visible_reply.py",
        c.check(typeset.draw.FONT, typeset.draw.DIGEST),
    )
    rows, counts, report = enroll()
    made = set()
    originals = []
    keys = []

    def pack(f):
        with ZipFile(f, "w") as z:
            for a, p, pair in rows:
                media, loc = typeset.materials(p["context"])
                originals.append(
                    dict(
                        id=p["id"],
                        passage=p["context"],
                        questions=[dict(q=v["q"], id=v["id"]) for v in pair],
                        media={k: s.add(z, made, v) for k, v in media.items()},
                    )
                )
                keys.append(
                    dict(
                        id=p["id"],
                        article=a["id"],
                        title=a["title"],
                        areas=loc,
                        questions=pair,
                    )
                )

    files = {"media.zip": c.install(s.W / "media.zip", pack)}
    with s.archive({"files": files}, "media.zip") as z:
        assert set(z.namelist()) == made
        for key in made:
            s.take(z, key)
    for name, payload in (("sources.gz", originals), ("answers.gz", keys)):
        files[name] = c.rows(s.W / name, payload)
        assert [p["id"] for p in c.consume(s.W / name, files[name])] == [
            p["id"] for p in payload
        ]
    assert len(rows) == len(originals) == len(keys)
    s.done(
        "reservation",
        t,
        b | c.pins([report]),
        admitted=len(rows) >= 64,
        paragraphs=len(rows),
        questions=len(rows) * 2,
        files=files,
        counts=counts,
        media=len(made),
        source="Official CMRC 2018 development, repeated diagnostic",
        new_training=False,
    )


def main(task, *args):
    with edition():
        if task == "reserve":
            return reserve(*args)
        from . import native, write, seal, grade, review

        return {
            "native": native,
            "write": write,
            "seal": seal,
            "grade": grade,
            "review": review,
        }[task].main(*args)


if __name__ == "__main__":
    main(*sys.argv[1:])
