"""Assign historical families before the new models can use any titles."""

from collections import Counter
import sys
import time
from research import stream_history_pairs as original
from research.stream_shelf import reader, scan, SHELF
from research.stream_legend import sha, read, write, EVIDENCE, ROOT
from research.stream_questions import available

PUBLIC = EVIDENCE / "illustrated"
LOCAL = ROOT / "illustrated"
PLAN = PUBLIC / "plan.md"
PANEL = PUBLIC / "panel.json"
OMIT = LOCAL / "omit.json"
INVENTORY = PUBLIC / "supply.json"
PARTS = ("standard", "change", "reserve")
HOLD = 96
PINS = {
    PLAN: "0d308817cbe9af5d84e2092d7f4d8c6263b8568e1b36f4d5abbcfb463f3b9fe2",
    original.SOURCE: "95c3380ea58031e29e1352b3fd32b9112c8ad8a7d012a73c343e3a37fcadfdee",
}


def source():
    if not __debug__ or any(sha(k) != p for k, p in PINS.items()):
        raise ValueError("Changed study")
    h = read(original.SOURCE)
    if h["files"] != original.lock(h["sign"]):
        raise ValueError("Original image release changed")
    return h


def questions(a, b, head=None):
    en = "the supplied sign" if head is None else f"‘{head}’"
    zh = "这个字" if head is None else f"“{head}”"
    x, y = original.STAGES[a], original.STAGES[b]
    return [
        f"Identify {en}, giving the character with its pinyin including the tone, illustrate it in {x[0]} followed by {y[0]} with one image each, and tell me in English how it was formed.",
        f"能把{zh}的现代写法和标调拼音列出来，先贴一幅{x[1]}再贴一幅{y[1]}，最后用英语说明造字来历吗？",
    ]


def private(part, name):
    if part not in PARTS or name not in ("inputs", "key"):
        raise ValueError("unknown panel")
    return LOCAL / (part + "-" + name + ".json")


def prepare(pin):
    if PANEL.exists() or LOCAL.exists():
        raise FileExistsError(PANEL)
    h = source()
    if sha(original.SOURCE) != pin:
        raise ValueError("Missing external sample")
    t = time.perf_counter()
    names = {x["family"] for s in read(original.EXCLUDED)["splits"].values() for x in s["cases"]}
    banned = set()
    with reader() as shelf, (original.TARGET / "test.bits").open("rb") as fp:
        names.update(p.group for c in "山人日水明馬马保" if (p := shelf.lookup(c)))
        data, counts = original.enroll(shelf, original.roster("test"), names)
        if counts != h["counts"]:
            raise ValueError("Wrong initial inventory")
        n = 0
        for part in original.PARTS:
            old = h["samples"][part]
            for i, z in enumerate(old["cases"]):
                _, _, case = original.make(shelf, fp, i, data[n])
                if case != z:
                    raise ValueError("Old selection not reproduced")
                names.add(case["family"])
                banned.update((case["rgba"], *case["target_sha"]))
                n += 1
        assert n == HOLD
        LOCAL.mkdir()
        samples = {}
        for part, size in zip(PARTS, [64, 64, 128], strict=True):
            raw = []
            truth = []
            cases = []
            for i, r in enumerate(data[n : n + size]):
                q, g, v = original.make(shelf, fp, i, r)
                if part == "change":
                    v["answer_classes"] = v["answer_classes"][::-1]
                    g["items"] = g["items"][::-1]
                    g["targets"] = g["targets"][::-1]
                    v["target_sha"] = v["target_sha"][::-1]
                    g["prompts"] = questions(*v["answer_classes"])
                    q["question"] = g["prompts"][i % 2]
                    q["direct"] = questions(*v["answer_classes"], q["typed"])[i % 2]
                    v.update(
                        question=original.h(q["question"]),
                        other=original.h(g["prompts"][1 - i % 2]),
                        direct=original.h(q["direct"]),
                    )
                assert v["family"] not in names and v["target_sha"] == g["targets"]
                names.add(v["family"])
                banned.update((v["rgba"], *v["target_sha"]))
                raw.append(q)
                truth.append(g)
                cases.append(v)
            for k, v in [("inputs", raw), ("key", truth)]:
                write(private(part, k), v)
            samples[part] = dict(
                n=len(raw),
                cases=cases,
                inputs=sha(private(part, "inputs")),
                key=sha(private(part, "key")),
                sources=Counter(a["original_source"] for a in cases),
                stages=Counter(k for a in cases for k in a["answer_classes"]),
            )
            n += size
    write(OMIT, dict(families=sorted(names), images=sorted(banned)))
    report = dict(
        source=sha(__file__),
        original=pin,
        plan=sha(PLAN),
        samples=samples,
        initial=counts,
        groups=len(names),
        rasters=len(banned),
        omitted=sha(OMIT),
        seconds=time.perf_counter() - t,
    )
    if any(samples[k]["n"] < 48 for k in PARTS[:2]):
        raise ValueError("Not enough material")
    write(PANEL, report)
    print(
        "selected",
        sha(PANEL),
        {k: s["n"] for k, s in samples.items()},
        len(names),
        len(banned),
        flush=True,
    )


def validate(pin):
    if not pin or sha(PANEL) != pin:
        raise ValueError("unverified panel")
    source()
    h = read(PANEL)
    if h["source"] != sha(__file__) or h["omitted"] != sha(OMIT) or sha(PLAN) != h["plan"]:
        raise ValueError("changed selection")
    return h


def inputs(pin, part):
    h = validate(pin)["samples"][part]
    f = private(part, "inputs")
    if sha(f) != h["inputs"]:
        raise ValueError("Changed source images")
    data = read(f)
    for row, q in zip(data, h["cases"], strict=True):
        if (
            row["id"] != q["id"]
            or row["rgba"] != q["rgba"]
            or original.h(row["question"]) != q["question"]
        ):
            raise ValueError("Wrong panel input")
        original.decode(row)
    return data


def protect(pin):
    validate(pin)
    obj = read(OMIT)
    blocked = set(obj["families"])
    raw = set(obj["images"])
    other = set()
    from PIL import Image
    from io import BytesIO
    from radial.stream_folio import Glyph

    with reader() as shelf:
        for _, p in scan(SHELF / "fit.db"):
            if p.group in blocked:
                for g in p.pictures:
                    with Image.open(BytesIO(shelf.picture(g))) as im:
                        raw.add(Glyph.from_image(im).digest)
                    other.add(g["sha"])
        for _, p in scan(SHELF / "fit.db"):
            if p.group in blocked:
                continue
            for g in p.pictures:
                with Image.open(BytesIO(shelf.picture(g))) as im:
                    if g["sha"] in other or Glyph.from_image(im).digest in raw:
                        blocked.add(p.group)
                        break
    return blocked, raw


def partition(p, blocked):
    if p.group in blocked or not p.head.isprintable() or len(p.head) > 96 or not p.head:
        return None
    return "dev" if int(original.h("illustrated-calibration-v1/" + p.group)[:8], 16) % 20 == 0 else "fit"


def supply(pin):
    t = time.perf_counter()
    if INVENTORY.exists():
        raise FileExistsError(INVENTORY)
    blocked, raw = protect(pin)
    counts = {k: Counter() for k in ("dev", "fit")}
    sections = {k: Counter() for k in counts}
    fields = {k: Counter() for k in counts}
    family = {k: set() for k in counts}
    for _, p in scan(SHELF / "fit.db"):
        z = partition(p, blocked)
        if z is None:
            continue
        c = counts[z]
        c["records"] += 1
        family[z].add(p.group)
        sections[z].update(s["source"] for s in p.sections)
        fields[z].update(list(available(p)))
        c["illustrated"] += bool(p.pictures)
        real = [q for q in p.pictures if q["stage"] in original.STAGES]
        c["paired"] += len(real) >= 2
        if len(real) >= 2:
            complete = [
                (s["source"], k) for s in p.sections for k in s["facts"] if k not in s["abridged"]
            ]
            c["paired_with_tone"] += ("unihan", "Mandarin") in complete
            c["paired_with_account"] += ("unihan", "Mandarin") in complete and any(
                k in complete
                for k in [
                    ("hanziyuan", "analysis"),
                    ("glyph-origin", "glyph origin"),
                    ("make-me-a-hanzi", "hint"),
                ]
            )
    assert not family["dev"].intersection(family["fit"])
    write(
        INVENTORY,
        dict(
            panel=pin,
            excluded=len(blocked),
            reserved_images=len(raw),
            counts=counts,
            sources=sections,
            facts=fields,
            families={k: len(v) for k, v in family.items()},
            seconds=time.perf_counter() - t,
        ),
    )
    print("supply", sha(INVENTORY), counts, len(blocked), flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "supply": supply}[sys.argv[1]](sys.argv[2])
