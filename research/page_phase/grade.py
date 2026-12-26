"""Restore the outputs, then compare exact replies and grid traversals."""

from functools import lru_cache
from pathlib import Path
import sys
import unicodedata

import numpy as np
from PIL import Image, ImageFont, ImageDraw

from research.visual_dialogue import common as c
from research.printed_language import grade as prior, study as old, project as origin
from . import study as s, seal

FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FACE = "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a"
SEED = 20261226
ROWS = s.W / "decisions.jsonl.gz"
LAYOUT = ("proportional", "fixed_cells")
METHODS = ("original", *s.VIEWS)
CASES = ("normal", "question_blank", "passage_blank")


def sources(pin):
    lock = s.read("sealed", pin)
    new = list(seal.read(lock["write"]))
    assert len(new) == lock["cases"] == 1152 and lock["digest"] == seal.checksum(new)
    data = s.read("data", lock["data"])
    cert = old.read("recount", data["baseline"])
    report = old.read("result", cert["result"])
    _, before, _, pool = prior.load(report["review"])
    assert cert["passed"] and len(pool) == 44
    olddata = old.read(
        "data",
        old.read("sealed", old.read("review", report["review"])["sealed"])["data"],
    )
    images = {item["id"]: item for item in olddata["sources"]}
    base = []
    for r in before:
        if r["arm"] == "original" and "__qa_" in r["case"]:
            q = images[r["case"]]
            assert q["source"] == r["source"]
            a, b = q["size"]
            assert a % 32 == b % 32 == 0
            base.append(dict(r, positions=(a * b) // 1024))
    assert len(base) == 192
    return base + new, pool, lock, cert["result"]


def prompts(pool):
    use = {r["source_id"]: r for r in pool.values() if r["kind"] == "qa"}
    roster = c.read(old.PARENT / "data/raw/cmrc2018/cmrc2018_train.json", prior.CMRC)
    texts = {}
    for item in roster["data"]:
        for sub in item["paragraphs"]:
            for q in sub["qas"]:
                if q["id"] in use:
                    ref = use[q["id"]]
                    passage = sub["context"]
                    assert c.digest(prior.normalized(passage)) == ref["group"]
                    assert ref["question"] == q["question"]
                    assert ref["answer"] in [a["text"] for a in q["answers"]]
                    texts[ref["id"]] = (
                        "資料：" + passage + "\n問題：" + ref["question"] + "\n回答："
                    )
    assert len(texts) == len(use) == 32
    return texts


def grid(pool):
    texts = prompts(pool)
    face = ImageFont.truetype(str(c.check(FONT, FACE)), 26, index=2)

    @lru_cache(None)
    def tile(ch):
        im = Image.new("L", (32, 32), 255)
        if not ch.isspace() and unicodedata.category(ch) != "Cf":
            d = ImageDraw.Draw(im)
            d.text(
                ((32 - d.textlength(ch, font=face)) / 2, 26),
                ch,
                fill=0,
                font=face,
                anchor="ls",
            )
            assert im.getextrema()[0] < 128
        return np.where(np.asarray(im) < 128, 0, 255).astype("uint8")

    for item in origin.source_records():
        name = item["original_case"]
        if item["layout"] != "fixed_cells" or not (
            name.startswith("qa_") and name.endswith("_normal")
        ):
            continue
        text = texts[name.removesuffix("_normal")]
        picture = origin.image(item).convert("L")
        a = 32 * picture.height // 32
        assert picture.width == 1024 and 0 <= a - len(text) < 32
        original = np.stack([tile(ch) for ch in text.ljust(a)]).reshape(-1, 32, 32, 32)
        assert original.transpose(0, 2, 1, 3).tobytes() == picture.tobytes()
    return texts


def compare_prefix(a, truth):
    # The denominator includes short answers and early stops.
    n = 0
    for x, y in zip(prior.normalized(a or ""), prior.normalized(truth)):
        if x != y:
            break
        n += 1
    return n


def score(answers, pool, texts):
    out = prior.evaluate(answers, {}, pool)
    for q, r in zip(out, answers, strict=True):
        row = q["layout"] == "fixed_cells" and q["view"] == "normal"
        text = texts[q["key"]]
        q.update(
            positions=r["positions"],
            packet=r["packet"],
            vertical=compare_prefix(r["answer"], text[31::32]) if row else None,
            horizontal=compare_prefix(r["answer"], text) if row else None,
        )
    assert len(out) == len(set((q["case"], q["arm"]) for q in out)) == 1344
    return out


def summary(rows):
    totals = {}
    for layout in LAYOUT:
        total = totals[layout] = {}
        target = prior.PRIOR[layout]
        prev = []
        for arm in METHODS:
            part = [r for r in rows if r["layout"] == layout and r["arm"] == arm]
            current = sorted(
                [r for r in part if r["view"] == "normal"], key=lambda r: r["key"]
            )
            assert [r["unit"] for r in current] == [
                k for k in range(1, 17) for _ in range(2)
            ]
            right = np.asarray([int(r["complete"]) for r in current])
            if arm == "original":
                prev = right
            n = len(current)
            diff = right - prev
            draws = np.random.Generator(np.random.PCG64(SEED)).integers(
                16, size=(10000, 16)
            )
            gap = diff.reshape(16, 2).mean(1)
            ci = np.percentile(gap[draws].mean(1), [2.5, 97.5])
            stats = dict(
                n=n,
                exact=int(right.sum()),
                both=int(right.reshape(16, 2).all(1).sum()),
                gains=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                gap=float(gap.mean()),
                ci=ci.tolist(),
                kept=sum(r["complete"] for r in current if r["key"][3:] in target),
                clear=sum(r["clear"] for r in current),
                stopped=sum(r["stopped"] for r in current),
                characters=sum(r["size"] for r in current),
                steps=sum(r["steps"] for r in current),
                positions=sum(r["positions"] for r in current),
                seconds=sum(r["seconds"] for r in current),
            )
            stats["erased"] = {
                v: sum(r["complete"] for r in part if r["view"] == v) for v in CASES[1:]
            }
            assert all(sum(r["view"] == v for r in part) == 32 for v in CASES)
            if layout == "fixed_cells":
                stats["starts"] = {
                    way + str(k): sum(r[way] >= k for r in current)
                    for way in ("horizontal", "vertical")
                    for k in (4, 8)
                }
            total[arm] = stats
    p = totals["proportional"]["flow"]
    f = totals["fixed_cells"]["flow"]
    ok = (
        f["ci"][0] > 0
        and p["gap"] >= 0
        and max(max(q["erased"].values()) for q in (p, f)) <= 2
    )
    return totals, ok


def main(pin):
    t = s.begin("result")
    answers, pool, lock, base = sources(pin)
    texts = grid(pool)
    rows = score(answers, pool, texts)
    sums, ok = summary(rows)
    bound = lock["bindings"] | s.bind(
        s.path("sealed"), old.path("result"), old.R / "grade.py", s.R / "grade.py"
    )
    assert ok in (True, False)
    s.publish(
        "result",
        t,
        bound,
        sealed=pin,
        baseline=base,
        table=sums,
        accepted=ok,
        files=c.rows(ROWS, rows),
        typeface=FACE,
        grid=len(texts),
        draws=10000,
        seed=SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
