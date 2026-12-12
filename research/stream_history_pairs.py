"""Order two illustrated requests per family before any consultation or answer.
Only the sealed input data are required by the inference owner. References
stay separate even though the typed control necessarily contains a head.
"""

import argparse
import base64
from collections import Counter
from io import BytesIO
import hashlib
from pathlib import Path
import time
import unicodedata

from PIL import Image

from radial.stream_folio import Glyph, png
from research.stream_heritage import CATEGORIES, TARGET, roster, original
from research.stream_shelf import reader
from research.stream_legend import EVIDENCE, ROOT, sha, read, write

P = EVIDENCE / "history"
D = ROOT / "history"
SOURCE = P / "sources.json"
OPT = EVIDENCE / "heritage"
INVENTORY = OPT / "inventory.json"
SIGN = OPT / "test.json"
EXCLUDED = EVIDENCE / "shelf/questions.json"
FIXED = {
    P / "plan.md": "3908cad64f5abd0fb296ba2e8b4141b6f5d7575fbe653f1419bd2c973343b772",
    INVENTORY: "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2",
    EVIDENCE / "shelf/fit.json": "22a5682db9ddd5c8e86d032b3d81c2679824e544545487446a95f1aec6c08cb6",
    EXCLUDED: "8790841b42b1f7d3fcd359aa558e2f458b5e18be557c1d8f897af1e180cab56d",
}
SIZE = 48
STAGES = {
    "oracle": ("oracle bone", "甲骨文"),
    "bronze": ("bronze inscription", "金文"),
    "spring_autumn": ("Spring and Autumn", "春秋文字"),
    "warring_states": ("Warring States", "战国文字"),
    "seal": ("seal script", "篆文"),
    "clerical": ("clerical script", "隶书"),
}
PARTS = ("original", "reserve")
VIEWS = ("typed", "drawing")


def h(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def asks(a, b):
    x, c = STAGES[a]
    y, d = STAGES[b]
    return [
        f"Which character is this? Write the modern character and its tone-marked Mandarin pinyin. Show me the {x} form first and the {y} form second, using the two actual drawings. Briefly explain the origin in English.",
        f"这是哪个字？请写出现代汉字和带声调符号的普通话拼音。请依次给出{c}、{d}的真实字形图片，各一幅。用英文简短解释这个字的起源。",
    ]


def lock(sign):
    if not sign:
        raise ValueError("Finish the separate sign evaluation first")
    pins = {**FIXED, SIGN: sign}
    if not all(sha(f) == d for f, d in pins.items()):
        raise ValueError("Changed registrations")
    x = read(SIGN)
    files = read(INVENTORY)["files"]
    if x["split"] != "test" or x["history"]["n"] != read(INVENTORY)["counts"]["test"]["images"]:
        raise ValueError("Incomplete sign study")
    # Check digests without opening a single saved score.
    for k, j in [("test-raw.jsonl.gz", "predictions"), ("test-grades.jsonl.gz", "grades")]:
        pins[TARGET / k] = x[j]
    for f in ("fit.bits", "test.bits", "fit.jsonl", "test.jsonl"):
        pins[TARGET / f] = files[f]
    if not all(sha(f) == d for f, d in pins.items()):
        raise ValueError("Unverified source inventory")
    for f in (
        __file__,
        "research/stream_heritage.py",
        "research/stream_shelf.py",
        "radial/stream_shelf.py",
        "radial/stream_folio.py",
    ):
        p = Path(f).resolve().relative_to(Path.cwd())
        pins[p] = sha(p)
    return {str(k): v for k, v in pins.items()}


def choose(page, row):
    c = row["c"]
    stage = CATEGORIES[row["stage"]]
    if page is None or page.head != c or len(c) != 1 or c != unicodedata.normalize("NFKC", c):
        return
    infos = [info["facts"] for info in page.sections if info["source"] == "unihan"]
    reading = next((x["Mandarin"] for x in infos if x.get("Mandarin") and x.get("definition")), None)
    origin = any(
        (s["source"] == "hanziyuan" and any(s["facts"].get(k) for k in ("original meaning", "analysis")))
        or (s["source"] in ("glyph-origin", "make-me-a-hanzi") and s["facts"])
        for s in page.sections
    )
    if not (reading and origin):
        return
    pool = {}
    for item in page.pictures:
        if (
            item["stage"] in STAGES
            and item["stage"] != stage
            and item["c"] == c
            and item["sha"] != row["sha"]
        ):
            pool.setdefault(item["stage"], item)
    out = []
    for k in sorted(pool, key=lambda k: h(f"stages-v1/{c}/{k}")):
        if not any(pool[k]["sha"] == r["sha"] for r in out):
            out.append(pool[k])
        if len(out) == 2:
            return reading, out


def enroll(shelf, rows, banned):
    seen = set()
    eligible = []
    for i, row in enumerate(rows):
        c = row["c"]
        if (
            c in seen
            or not 0 <= row["stage"] < len(CATEGORIES)
            or CATEGORIES[row["stage"]] not in STAGES
        ):
            continue
        seen.add(c)
        page = shelf.lookup(c)
        if page is None or page.group in banned:
            continue
        ok = choose(page, row)
        if ok:
            reading, items = ok
            eligible.append(
                dict(
                    rank=h("two-forms-v1/" + c),
                    family=page.group,
                    source=i,
                    raw=row,
                    mandarin=reading,
                    page=h(page.text()),
                    items=items,
                )
            )
    groups = {}
    for r in sorted(eligible, key=lambda r: r["rank"]):
        groups.setdefault(r["family"], r)
    return list(groups.values()), dict(
        first=len(seen),
        eligible=len(eligible),
        families=len(groups),
        extra_heads=len(eligible) - len(groups),
    )


def decode(payload):
    encoded = base64.b64decode(payload["image"], validate=True)
    if h(encoded) != payload["source_sha"]:
        raise ValueError("Damaged original")
    with Image.open(BytesIO(encoded)) as pic:
        pic.load()
        if (
            pic.format != "PNG"
            or pic.info
            or pic.mode != "L"
            or pic.width != pic.height
            or pic.width not in (32, 64)
        ):
            raise ValueError("Expected anonymous original ink")
        if Glyph.from_image(pic).digest != payload["rgba"]:
            raise ValueError("Source pixels changed")
        return pic.copy()


def make(shelf, fp, i, record):
    row = record["raw"]
    stages = [z["stage"] for z in record["items"]]
    prompts = asks(*stages)
    image = original(fp, row)
    raw = png(image)
    ins = dict(
        id=h("paired-forms/" + record["rank"]),
        image=base64.b64encode(raw).decode(),
        source_sha=h(raw),
        rgba=Glyph.from_image(image).digest,
        question=prompts[i % 2],
        typed=row["c"],
    )
    if decode(ins).tobytes() != image.tobytes():
        raise ValueError("Image import discrepancy")
    targets = []
    for z in record["items"]:
        with Image.open(BytesIO(shelf.picture(z))) as im:
            targets.append(Glyph.from_image(im).digest)
    if len(set([ins["rgba"], *targets])) != 3:
        raise ValueError("Visual collision")
    key = dict(record, id=ins["id"], prompts=prompts, targets=targets)
    public = dict(
        id=ins["id"],
        family=record["family"],
        sha=ins["source_sha"],
        rgba=ins["rgba"],
        question=h(ins["question"]),
        other=h(prompts[1 - i % 2]),
        language=("en", "zh")[i % 2],
        original_source=row["source"],
        original_class=CATEGORIES[row["stage"]],
        answer_classes=stages,
        target_sha=targets,
        match_rank=record["rank"],
    )
    return ins, key, public


def path(part, what):
    if part not in PARTS or what not in ("inputs", "key"):
        raise ValueError("Unknown history request")
    return D / f"{part}-{what}.json"


def prepare(sign):
    if SOURCE.exists() or any(path(p, k).exists() for p in PARTS for k in ("inputs", "key")):
        raise FileExistsError("Illustration sample already selected")
    tic = time.monotonic()
    files = lock(sign)
    excluded = {c["family"] for s in read(EXCLUDED)["splits"].values() for c in s["cases"]}
    with reader() as shelf, (TARGET / "test.bits").open("rb") as fp:
        excluded.update(p.group for c in "山人日水明馬马保" if (p := shelf.lookup(c)))
        data, counts = enroll(shelf, roster("test"), excluded)
        # Recheck actual outline separation, independent of the archive order.
        fit = {x["shape"] for x in roster("fit")}
        if any(r["raw"]["shape"] in fit for r in data):
            raise ValueError("Fitted drawing in comparison")
        results = {}
        public = []
        for j, name in enumerate(PARTS):
            selected = data[j * SIZE : (j + 1) * SIZE]
            sets = [make(shelf, fp, i, r) for i, r in enumerate(selected)]
            cases = [x[2] for x in sets]
            public.extend(cases)
            write(path(name, "inputs"), [x[0] for x in sets])
            write(path(name, "key"), [x[1] for x in sets])
            results[name] = dict(
                n=len(cases),
                cases=cases,
                inputs=sha(path(name, "inputs")),
                key=sha(path(name, "key")),
                sources=Counter(x["original_source"] for x in cases),
                classes=Counter(x["original_class"] for x in cases),
                answers=Counter(y for x in cases for y in x["answer_classes"]),
            )
        all_drawings = [d for r in public for d in [r["rgba"], *r["target_sha"]]]
        duplicate = len(all_drawings) - len(set(all_drawings))
        if len({x["family"] for x in public}) != len(public) or files != lock(sign):
            raise ValueError("Changed or repeated collection")
    write(
        SOURCE,
        dict(
            files=files,
            sign=sign,
            counts=counts,
            excluded=len(excluded),
            cross_case_repeated_rasters=duplicate,
            samples=results,
            seconds=time.monotonic() - tic,
        ),
    )
    print(sha(SOURCE), counts, {s: t["sources"] for s, t in results.items()}, duplicate, flush=True)


def checked(pin, part="original"):
    if not pin or sha(SOURCE) != pin:
        raise ValueError("External roster hash required")
    spec = read(SOURCE)
    if lock(spec["sign"]) != spec["files"]:
        raise ValueError("History sources changed")
    for k, p in spec["samples"].items():
        if any(sha(path(k, z)) != p[z] for z in ("inputs", "key")):
            raise ValueError("Roster incomplete")
    return spec["samples"][part]


def inputs(pin, part="original"):
    info = checked(pin, part)
    sources = read(path(part, "inputs"))
    for row, pub in zip(sources, info["cases"], strict=True):
        if (
            h(row["question"]) != pub["question"]
            or h("two-forms-v1/" + row["typed"]) != pub["match_rank"]
            or any(row[k] != pub[j] for k, j in [("id", "id"), ("rgba", "rgba"), ("source_sha", "sha")])
        ):
            raise ValueError("Changed test document")
        decode(row)
    return sources


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("sign")
    prepare(arg.parse_args().sign)
