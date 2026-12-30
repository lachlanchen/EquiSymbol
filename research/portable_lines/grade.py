"""Check every transferred glyph cell before comparing with previous predictions."""

from collections import Counter
from io import BytesIO
from statistics import median
import sys
from zipfile import ZipFile
import numpy as np
from PIL import Image
from . import study as s
from .study import c
from .emit import ARCHIVE, REPLIES

SEED = 20261231
N = 10_000
GRADES = "checked.jsonl.gz"


def inspect(submission, z, media, pool):
    from equisymbol.visible_reply import Carrier

    r, files, row = submission["answer"], submission["files"], submission["request"]
    if r["error"] is not None:
        assert r["text"] is None and not files
        return None, [], 0
    meta = r["meta"]
    ink = Carrier.receive(pool, z.read(files["eqg"]))
    assert not ink.corrections
    assert "".join(x if x is not None else "□" for x in ink.characters) == r["text"]
    n = len(ink.ink)
    assert 1 <= n <= 96 and n == meta["glyphs"]
    assert len(ink.unidentified) == meta["unknown"]
    image = Image.open(BytesIO(z.read(files["png"]))).convert("RGBA")
    assert image.size == (min(n, 12) * 32 + 12, ((n + 11) // 12) * 32 + 12)
    for j, g in enumerate(ink.ink.cells):
        x = 6 + j % 12 * 32
        y = 6 + j // 12 * 32
        if g.width == g.height == 32:
            assert image.crop((x, y, x + 32, y + 32)).tobytes() == g.rgba
    boxes = []
    if meta["bank"] is None:
        cuts = meta["cuts"]
        assert len(cuts) == n and meta["right"] - meta["left"] == n
        crop = Carrier.receive(pool, z.read(files["source"]))
        assert not crop.corrections and len(crop.ink) == n
        page = Image.open(BytesIO(media.read(row["page"]))).convert("RGBA")
        for g, cut in zip(crop.ink.cells, cuts, strict=True):
            x, y, r, b, _, _ = cut
            assert 0 <= x < r <= page.width and 0 <= y < b <= page.height
            assert (g.width, g.height) == (r - x, b - y) and g.rgba == page.crop(
                (x, y, r, b)
            ).tobytes()
            boxes.append(cut[:4])
    else:
        assert not meta["cuts"] and "source" not in files and 0 <= meta["bank"] < 8
    return None if ink.unidentified else "".join(ink.characters), boxes, n


def read(pin):
    from radial.ilm.tokens import lexicon

    doc = s.verified("browser", pin)
    assert doc["requests"] == 768
    c.check(s.HTML, doc["package"])
    pool = lexicon()
    items = []
    with ZipFile(s.MEDIA / "screens.zip") as screens, ZipFile(
        c.check(s.W / ARCHIVE, doc["files"][ARCHIVE])
    ) as z:
        names = set(z.namelist())
        assert len(names) == doc["distinct"] == len(z.infolist())
        assert all(c.digest(z.read(h)) == h for h in names)
        for sample, req in zip(
            c.consume(s.W / REPLIES, doc["files"][REPLIES]), s.screens(), strict=True
        ):
            assert sample["request"] == req
            text, boxes, n = inspect(sample, z, screens, pool)
            items.append(dict(**sample, text=text, boxes=boxes, glyphs=n))
        assert {k for t in items for k in t["files"].values()} == names
    return items


def credits(value, refs, within):
    from research.stream_camera.grade import score

    exact = physical = False
    f1 = 0.0
    for key, target in refs:
        ok, p = score(value, key)
        f1 = max(f1, p)
        exact |= ok
        if (
            ok
            and target
            and 5 * len(within & target) >= 4 * max(len(target), len(within))
        ):
            physical = True
    return dict(
        exact=int(exact),
        f1=f1,
        physical=int(physical),
        answered=int(bool(value and value.strip())),
    )


def join(items):
    from research.stream_camera import grade as old, origin

    verify = c.read(s.PREV / "check.json", s.OLD)
    assert verify["verified"]
    original = c.read(s.PREV / "result.json", verify["result"])
    closure = c.read(s.PREV / "closure.json", original["closure"])
    assert closure["render"] == s.SCREEN
    tables = {
        k: c.read(s.PREV / (k + ".json"), v) for k, v in closure["emissions"].items()
    }
    view = c.read(s.PREV / "render.json", s.SCREEN)
    roster = c.read(s.PREV / "source.json", view["source"])

    def rows(name, doc):
        return c.consume(s.MEDIA / name, doc["files"][name])

    def index(r):
        return (r["position"], r["slot"], r["view"])

    gold = {
        index(r): r for r in rows("scores.jsonl.gz", original) if r["part"] == "intact"
    }
    answers = {
        index(r["ref"]): r
        for r in rows("lines.jsonl.gz", tables["lines"])
        if r["part"] == "intact"
    }
    shape = {
        (r["index"], r["view"]): r["items"][0] for r in rows("centers.jsonl.gz", view)
    }
    raw = {k: origin.original(k) for k in ("wiki", "reddit")}
    sources = list(rows("sources.jsonl.gz", roster))
    assert len(sources) == 192 and len(answers) == len(gold) == len(items) == 768
    grade = []
    for item in items:
        r = item["request"]
        k = index(r)
        i = r["position"]
        ref = gold.pop(k)
        previous = answers.pop(k)
        assert all(previous["ref"][name] == v for name, v in r.items())
        row = sources[i]
        assert r["id"] == row["id"] == ref["id"]
        src = row["corpus"]
        q = raw[src][row["document"]]["paragraphs"][row["paragraph"]]["qas"][r["slot"]]
        assert c.digest(q["id"]) == row["identifiers"][r["slot"]]
        refs = old.targets(row["passage"], q["answers"])

        def metric(text, boxes):
            frame = shape[i, r["view"]]
            return credits(text, refs, old.positions(row["passage"], frame, boxes))

        target = ref["arms"]["lines"]
        v = previous["reply"]["text"]
        previous_boxes = (previous["trace"] or {}).get("boxes")
        m = metric(v, previous_boxes)
        assert all(abs(v - target[key]) < 1e-12 for key, v in m.items())
        a = item["answer"]
        z = metric(item["text"], item["boxes"])
        grade.append(
            dict(
                position=i,
                slot=r["slot"],
                view=r["view"],
                id=r["id"],
                corpus=src,
                local=z,
                lines=m,
                same=int(bool(v and item["text"] == v)),
                layout_equal=int(
                    item["boxes"] == previous_boxes and bool(item["boxes"])
                ),
                same_surface=int(
                    item["files"].get("eqg") == previous["reply"].get("reading")
                    and bool(item["files"])
                ),
                same_source=int(
                    item["files"].get("source") == previous["reply"].get("raw")
                    and bool(item["boxes"])
                ),
                stop=a["kind"],
                unknown=int(bool(item["glyphs"] and item["text"] is None)),
                worker_ms=a.get("meta", {}).get("ms"),
                seconds=a["to_answer_s"],
                ui_seconds=a["submit_to_answer_s"],
                marks=item["glyphs"],
                source_marks=len(item["boxes"]),
            )
        )
    assert not answers and not gold
    return grade


def summary(rows):
    widths = Counter(x["position"] for x in rows)
    assert set(widths.values()) == {4}
    m = {"rows": len(rows), "pages": len(widths)}
    for k in ("local", "lines"):
        totals = {
            n: sum(row[k][n] for row in rows)
            for n in ("exact", "answered", "physical", "f1")
        }
        totals["f1"] /= len(rows)
        hits = np.asarray([r[k]["exact"] for r in rows]).reshape(-1, 2, 2)
        totals["both_layouts"] = int(hits.prod(2).sum())
        totals["both_questions"] = int(hits.prod(1).sum())
        m[k] = totals
    for k in (
        "same",
        "same_surface",
        "same_source",
        "layout_equal",
        "unknown",
        "marks",
        "source_marks",
    ):
        m[k] = sum(row[k] for row in rows)
    m["stops"] = dict(Counter(r["stop"] for r in rows))
    for k in ("seconds", "ui_seconds", "worker_ms"):
        times = [r[k] for r in rows if r[k] is not None]
        m[k] = dict(
            n=len(times),
            median=median(times) if times else None,
            p90=float(np.quantile(times, 0.9)) if times else None,
            total=sum(times),
        )
    return m


def compare(rows):
    data = np.asarray(
        [
            [r["local"][k] - r["lines"][k] for k in ("exact", "f1", "physical")]
            for r in rows
        ],
        dtype="f8",
    )
    assert data.shape == (768, 3)
    rng = np.random.Generator(np.random.PCG64(SEED))
    observations = data.reshape(192, 4, 3).mean(1)
    draws = observations[rng.integers(0, 192, size=(N, 192))].mean(axis=1)
    return {
        k: dict(
            estimate=float(data[:, j].mean()),
            interval=np.quantile(draws[:, j], [0.025, 0.975]).tolist(),
            gain=int((data[:, j] > 0).sum()),
            loss=int((data[:, j] < 0).sum()),
        )
        for j, k in enumerate(("exact", "f1", "physical"))
    }


def run(pin):
    t = s.open_stage()
    doc = s.verified("browser", pin)
    release = s.verified("release", doc["release"])
    assert doc["package"] == release["package"]["sha256"]
    data = read(pin)
    results = join(data)
    assert all(
        [r["position"], r["slot"], r["view"]]
        == [i // 4, i // 2 % 2, ("page", "phone")[i % 2]]
        for i, r in enumerate(results)
    )
    scores = summary(results)
    paired = compare(results)
    assert scores["lines"]["exact"] == 543 and scores["lines"]["physical"] == 518
    decision = dict(
        f1=paired["f1"]["interval"][0] > -0.03,
        coverage=scores["local"]["answered"] >= 0.95 * 768,
        size=release["package"]["bytes"] < 90 << 20,
        user_interface=release["verified"],
    )
    segments = {
        src: summary([r for r in results if r["corpus"] == src])
        for src in ("wiki", "reddit")
    }
    files = {GRADES: c.rows(s.W / GRADES, results)}
    s.release(
        "result",
        t,
        s.sources()
        | c.pins([s.A / "browser.json", s.A / "release.json", s.PREV / "check.json"]),
        old_check=s.OLD,
        browser=pin,
        files=files,
        overall=scores,
        strata=segments,
        paired=paired,
        tests=decision,
        delivered=all(decision.values()),
        samples=N,
        seed=SEED,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
