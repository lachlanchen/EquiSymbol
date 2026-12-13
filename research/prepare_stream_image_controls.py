"""Matched intervention inputs for the same local checkpoint and photograph processor."""

from __future__ import annotations
from time import perf_counter
from collections import Counter
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo
from io import BytesIO
from tempfile import TemporaryDirectory
from PIL import Image
from research import prepare_stream_page_language as old
from research import check_stream_page_inputs as original
from research import emit_stream_page_language as run
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

OUT = old.OUT / "alignment"
FOLDER = old.ROOT / "alignment"
ROOT = FOLDER / "inputs"
BRIEF = OUT / "design.md"
PREP = OUT / "inputs.json"
PLAN = "70a7a737d96a9bfa879b55fa9873a7f7081115f92322b11ea69cc9447505593b"
PRIOR = "2756e586f21a419b7fc628d53ad984c398419ccdb6e5a35ea51f95d6584765f4"
RESULT = "d1ec75aba75e4c77da4388cb793e891ed438f4e57d3eede26052cfbfd934aa7c"
REVIEW = "433d8d7bd42890c7e7c2e490d520c6fa62891d1c9597029aec096bd8d9db8dec"
ARMS = ("blank", "unrelated", "exchange", "unjoined", "published")
HISTORY = ("noisy-combined", "noisy-photo", "noisy-learned", "typed")
FILE = "research/prepare_stream_image_controls.py"


def checks():
    if (
        not __debug__
        or sha(BRIEF) != PLAN
        or sha(run.FREEZE) != PRIOR
        or sha(old.OUT / "result.json") != RESULT
        or sha(old.OUT / "verification.json") != REVIEW
    ):
        raise ValueError("Design and complete original comparison required")
    assert read(run.FREEZE)["bindings"] == run.pins()
    return {
        str(f): sha(f)
        for f in [
            FILE,
            BRIEF,
            run.FREEZE,
            old.OUT / "result.json",
            old.OUT / "verification.json",
            old.CARD,
            old.PHOTOS,
            old.HERE,
            original.SRC,
            run.HERE,
        ]
    }


def pictures(raw, donor):
    with Image.open(BytesIO(raw)) as a, Image.open(BytesIO(donor)) as b:
        blank = Image.new("RGB", a.size, (255, 255, 255))
        other = b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS)

        def encode(im):
            z = BytesIO()
            im.save(z, format="PNG", compress_level=4)
            return z.getvalue()

        return a.size, encode(blank), encode(other)


def schedule():
    _, past, _ = old.verify(run.PIN)
    _, articles, _, _, _ = old.old.verify(old.TRANSFER)
    _, _, logs = old.flow.verify(old.PAGES)
    history = {(r["id"], r["number"], r["arm"]): r for r in past if r["task"] == "read"}
    roster = {r["id"]: r for r in articles if r["task"] == "read"}
    readings = {r["id"]: r for r in logs["boundaries"][:344] if r["style"] == "noisy"}
    assert len(roster) == len(readings) == 172 and set(roster) == set(readings)
    return history, roster, readings


def requests(archive):
    earlier, articles, readings = schedule()
    with ZipFile(old.PHOTOS) as photos:
        saved = set()
        for who, r in articles.items():
            other = r["donor"]
            actual, foil = readings[who], readings[other]
            assert other != who and articles[other]["lang"] == r["lang"]
            raw = photos.read(actual["photo"])
            donor = photos.read(foil["photo"])
            assert (
                raw != donor
                and old.digest(raw) == actual["photo"]
                and old.digest(donor) == foil["photo"]
            )
            size, blank, swap = pictures(raw, donor)
            cases = [blank, swap, raw, raw, raw]
            for blob in (blank, swap, raw):
                key = old.digest(blob)
                if key not in saved:
                    saved.add(key)
                    archive.writestr(ZipInfo(key), blob)
            context = actual["versions"]["learned-line"]
            contexts = [
                context,
                context,
                foil["versions"]["learned-line"],
                actual["versions"]["camera-line"],
                r["source"],
            ]
            assert context != contexts[2]
            for j, question in enumerate(r["questions"]):
                before = earlier[who, j, "noisy-combined"]
                assert before["image"] == actual["photo"]
                for arm, text, blob in zip(ARMS, contexts, cases, strict=True):
                    prompt = old.parallel.reading(text, question, r["lang"])
                    if arm in ("blank", "unrelated"):
                        assert prompt == before["text"]
                    if arm in ("unjoined", "published"):
                        assert (
                            prompt
                            == earlier[who, j, "noisy-camera" if arm == "unjoined" else "typed"]["text"]
                        )
                    image = old.digest(blob)
                    yield dict(
                        id=who,
                        number=j,
                        lang=r["lang"],
                        task="read",
                        arm=arm,
                        image=image,
                        text=prompt,
                        size=list(size),
                        earlier=before["key"],
                        donor=other,
                        key=old.key("read", prompt, image),
                    )


def consolidate(rows):
    distinct = {}
    counts = Counter()
    for r in rows:
        assert r["key"] == old.key("read", r["text"], r["image"])
        counts[r["arm"]] += 1
        t = {k: r[k] for k in ("text", "image", "key", "task")}
        assert distinct.setdefault(r["key"], t) == t
    assert counts == {arm: 344 for arm in ARMS}
    assert len({(r["id"], r["number"], r["arm"]) for r in rows}) == len(rows)
    return list(distinct.values())


def verify(pin):
    if not pin or sha(PREP) != pin:
        raise ValueError("Sources not sealed")
    m = read(PREP)
    assert m["bindings"] == checks() and m["pictures"] == sha(ROOT / "images.zip")
    rows = list(load_rows(ROOT / "questions.jsonl.gz", m["questions"]))
    distinct = consolidate(rows)
    assert m["logical"] == len(rows) and m["physical"] == len(distinct)
    return m, rows, distinct


def main(plan):
    t = perf_counter()
    cg = cpu()
    assert plan == PLAN and not ROOT.exists() and not PREP.exists()
    fixed = checks()
    FOLDER.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=FOLDER) as temp:
        p = Path(temp)
        with ZipFile(p / "images.zip", "w") as z:
            rows = list(requests(z))
        distinct = consolidate(rows)
        print("inputs", len(rows), len(distinct), flush=True)
        stamp = save_rows(p / "questions.jsonl.gz", rows)
        _, joint = old.old.lexicon()
        wrapper = original.untrained(joint)
        patches = {}
        largest = 0
        with ZipFile(p / "images.zip") as photos, ZipFile(p / "scratch.zip", "w") as z:
            scratch = run.Archive(z, joint)
            for j, r in enumerate(distinct):
                q, _ = run.prepare(wrapper, scratch, r, photos)
                assert len(q.planes) == 1
                patches[r["key"]] = q.planes[0].length
                largest = max(largest, len(q.ids))
                if (j + 1) % 512 == 0:
                    print("admit", j + 1, flush=True)
        (p / "scratch.zip").unlink()
        past = read(run.FREEZE)
        f = "replies.jsonl.gz"
        base = {v["key"]: v["prompt"] for v in load_rows(run.ROOT / f, past["files"][f])}
        for r in rows:
            assert patches[r["key"]] == sum(j["positions"] for j in base[r["earlier"]]["images"])
        details = dict(
            bindings=fixed,
            questions=stamp,
            pictures=sha(p / "images.zip"),
            logical=len(rows),
            physical=len(distinct),
            images=len(set(s["image"] for s in rows)),
            longest=largest,
            max_patches=max(patches.values()),
            cost=receipt(cg, t),
        )
        assert checks() == fixed
        p.rename(ROOT)
    write(PREP, details)
    print(sha(PREP), details["longest"], details["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
