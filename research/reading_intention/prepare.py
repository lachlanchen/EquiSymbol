"""Natural contrasts in fitting material, with pictures archived before encoding."""

from collections import Counter
from io import BytesIO
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from research.illustrated_order import language as g
from . import choose as d
from .choose import c, ink

FIT = d.E / "prepared.json"
ROOT = d.W / "pictures"
N = 2048
COUNT = N * 10
ROUTES = ("photo", "meaning")
RESERVED = {g.normalize(q) for lang in d.HELD for r in lang for q in r} | g.RESERVED
LIMITS = ("other", "forward", "reverse")
BRIEF = (
    (
        "@ over time",
        "Evolution of @",
        "All the script stages of @",
        "A timeline showing @",
        "The graphical history of @",
        "What did @ look like at different times?",
        "The forms of @ over the years.",
        "A chart of how @ changed.",
    ),
    (
        "想问一下@的演化",
        "@字演变图",
        "@是如何演化的",
        "@从前到现在的几种写法",
        "古今@字对照",
        "@的演进",
        "@字的变化史",
        "各时期的@字",
        "@字的演变",
    ),
)
OPPOSITE = (
    (
        "Go from the last stage to the first.",
        "Newest first.",
        "Take it in reverse order.",
        "End with the ancient form.",
        "Make it a countdown from the present.",
    ),
    (
        "时间从晚往早。",
        "往前倒着看。",
        "最后才是最早的。",
        "由新及旧。",
        "按时间反过来。",
    ),
)
OTHER = (
    (
        "Can you explain how the meaning of @ has changed?",
        "What is the earliest meaning of @?",
        "How has the pronunciation of @ evolved?",
        "Give me the original definition of @.",
        "I only want one example of the oldest @.",
        "Write @ in the seal script, then give the meaning.",
        "I'd like the early pronunciation of @ and the modern one.",
        "From the book, tell me how to pronounce @.",
        "Give me the radical in @.",
        "Explain the meaning and origin of @.",
        "What word contains @?",
        "Tell me about @.",
    ),
    (
        "@的含义有过什么变化？",
        "帮我查@最早的含义。",
        "@的读音为什么会变？",
        "只要@最早的那种写法。",
        "我想知道@的篆体。",
        "@的甲骨文是什么样的",
        "@的解释和造字法",
        "请分析@的构字方式。",
        "只看@的金文。",
        "把@翻译成英文。",
        "@在古代是什么意思？",
        "@怎么读",
        "@的词源是什么？",
    ),
)


def bindings(pin):
    return {
        **d.pins(),
        str(d.SOURCE): pin,
        **c.pins(
            [
                d.R / "prepare.py",
                d.old.R / "language.py",
                "research/visual_focus/questions.py",
                "research/visual_library/phrasing.py",
            ]
        ),
    }


def choose(row, zh, i, rng):
    h = row["title"]
    if i < 2:
        if rng.random() < 0.18:
            template = rng.choice(BRIEF[zh])
            if i:
                template += ("" if zh else " ") + rng.choice(OPPOSITE[zh])
            return template.replace("@", h), template
        t, p, _ = g.positive(h, zh, i, rng)
        return t, t[:p] + "@" + t[p + 1 :]
    if i == 2 and rng.random() < 0.55:
        template = rng.choice(OTHER[zh])
        return template.replace("@", h), template
    if i == 3:
        candidates = [q for q in row["questions"] if q["zh"] == zh]
        if candidates:
            t = candidates[0]["text"]
            return t, t.replace(h, "@")
    t, p, _ = g.negative(row, 2 + zh, rng)
    return t, t[:p] + "@" + t[p + 1 :]


def training(forbid, photos, counts):
    all_rows = d.old.vl.source(d.old.history.LIB, "fit")
    ordered = {p: [x for x in all_rows if x["pool"] == p] for p in ("sign", "word")}
    assert len(ordered["word"]) == len(ordered["sign"]) == N
    rng = random.Random(d.SEED)
    for i in range(N):
        for j in range(10):
            row = ordered["sign" if j < 8 else "word"][i]
            zh = j // 4 if j < 8 else j % 2
            label = (1, 2, 0, 0, 1, 2, 0, 0, 0, 0)[j]
            for tries in range(200):
                if j < 8:
                    text, base = choose(row, zh, j % 4, rng)
                else:
                    if not tries:
                        text = row["questions"][j - 8]["text"]
                    else:
                        text, _, _ = g.negative(row, 2 + zh, rng)
                    base = text.replace(row["title"], "@")
                if g.normalize(base) in RESERVED or g.normalize(text) in forbid:
                    counts["wording"] += 1
                    continue
                face = bool(rng.getrandbits(1))
                if not ink.supported(text, face):
                    counts["font"] += 1
                    continue
                amount = rng.randint(1, 31) if rng.random() < 0.75 else 0
                try:
                    picture = ink.snapshot(text, serif=face, damage=amount)
                except ValueError as exc:
                    if not str(exc).startswith(
                        (
                            "No ink",
                            "No visible glyph",
                            "Use more compact",
                            "A page has one",
                            "Cluster beginning",
                            "Use a shorter glyph",
                        )
                    ):
                        raise
                    counts["unprintable"] += 1
                    continue
                key = ink.visual_hash(picture)
                if key in photos:
                    counts["picture"] += 1
                    continue
                yield (
                    dict(
                        i=10 * i + j,
                        rank=row["rank"],
                        family=row["family"],
                        subject=row["title"],
                        slot=j,
                        task=label,
                        wording=c.digest(text),
                        text=text,
                        serif=face,
                        damage=amount,
                        picture=key,
                    ),
                    picture,
                )
                break
            else:
                raise ValueError(f"Training request failed at {i}/{j}")


def put(z, used, row, image):
    out = BytesIO()
    image.save(out, format="PNG", compress_level=1)
    raw = out.getvalue()
    key = c.digest(raw)
    if key not in used:
        z.writestr(ZipInfo(key + ".png"), raw)
        used.add(key)
    row["png"] = key
    row["size"] = image.size
    return row


def picture(z, r):
    raw = z.read(r["png"] + ".png")
    img = ink.snapshot(raw)
    if (
        ink.visual_hash(img) != r["picture"]
        or c.digest(raw) != r["png"]
        or list(img.size) != list(r["size"])
    ):
        raise ValueError("Broken visual request")
    return img


def build(pin):
    start = c.start()
    if FIT.exists() or ROOT.exists():
        raise FileExistsError(FIT)
    files = bindings(pin)
    c.verify(files)
    rows, held, used, forbid, photos, counts = [], [], set(), set(), set(), Counter()
    with TemporaryDirectory(dir=d.W) as tmp:
        folder = Path(tmp) / "photographs"
        folder.mkdir()
        p = folder / "questions.zip"
        with ZipFile(p, "w") as z:
            for r, img, text in d.held(pin):
                forbid.add(g.normalize(text))
                photos.add(r["picture"])
                r["i"] = len(held)
                held.append(put(z, used, r, img))
            summary = Counter(r["group"] for r in held)
            assert summary == dict(
                fresh=len(d.panel(pin)) * 4,
                ordinary=len(d.panel(pin)) * 2,
                reused=512,
                facts=512,
                sign=512,
                word=384,
                general=1483,
            )
            print("evaluation", summary, flush=True)
            for r, im in training(forbid, photos, counts):
                rows.append(put(z, used, r, im))
                if len(rows) % 2048 == 0:
                    print(
                        "training",
                        len(rows),
                        round(c.cost(start)["wall_s"], 2),
                        flush=True,
                    )
        assert len(rows) == COUNT
        fresh = [r for r in held if r["group"] == "fresh"]
        assert not ({r["family"] for r in rows} & {r["family"] for r in fresh})
        assert not (
            {c.identity(r["subject"]) for r in rows}
            & {c.identity(r["subject"]) for r in fresh}
        )
        xy = Counter()
        seen = {}
        for r in rows:
            xy[LIMITS[r["task"]]] += 1
            assert r["picture"] not in photos and g.normalize(r["text"]) not in forbid
            if seen.setdefault(r["picture"], r["task"]) != r["task"]:
                raise ValueError("Two actions for one picture")
        ids = {
            k + ".jsonl.gz": c.rows(folder / (k + ".jsonl.gz"), values)
            for k, values in (("train", rows), ("held", held))
        }
        ids[p.name] = c.sha(p)
        doc = dict(
            bindings=files,
            source=pin,
            files=ids,
            evaluation=summary,
            training=xy,
            draws_rejected=counts,
            examples=len(rows),
            distinct_training_images=len(seen),
            distinct_evaluation_images=len(photos),
            distinct_training_questions=len({r["wording"] for r in rows}),
            overlap=dict(images=0, normalized=0),
            bytes=p.stat().st_size,
        )
        c.verify(files)
        folder.rename(ROOT)
    print(
        "prepared", c.save(FIT, dict(**doc, cost=c.cost(start))), xy, counts, flush=True
    )


def checked(pin):
    t = c.read(FIT, pin)
    if t["bindings"] != bindings(t["source"]):
        raise ValueError("Invalid picture dependencies")
    c.verify(t["bindings"])
    return t


def roster(t, name):
    f = name + ".jsonl.gz"
    rows = list(c.consume(ROOT / f, t["files"][f]))
    assert [r["i"] for r in rows] == list(range(len(rows)))
    return rows


def archive(t):
    return ZipFile(c.check(ROOT / "questions.zip", t["files"]["questions.zip"]))


if __name__ == "__main__":
    build(*sys.argv[1:])
