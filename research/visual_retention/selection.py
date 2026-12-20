"""Build a question-only manifest. Do not request the ARC answer column."""

from collections import Counter
from io import BytesIO
import torch
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
import pyarrow.parquet as pq

from equisymbol.visual_dialogue import ink, prompt
from research.visual_dialogue import common as c, corpus, device
from research import public_qa_data as qa

C = Path("research/visual_retention")
E = c.BASE / "visual-retention"
W = c.HOME / "visual-retention"
D = Path("evidence/dialogue-stage-v1")
Q = qa.WORK / "dialogue" / "ifeval.json"
LIMIT = {"arc": 16, "mgsm": 256, "ifeval": 512}
COUNTS = {"arc": 1170, "mgsm": 250, "ifeval": 64}
VIEWS = ("typed", "picture")
FILES = ("panel.jsonl.gz", "inputs.zip")
PINS = {
    str(
        E / "protocol.md"
    ): "6baeeeec9d2aab5c1627ba9918ae050e4a03819dfa24b12c0385ad9524e5ff21",
    str(
        qa.OUT / "reservation.json"
    ): "56b194daf95b2194364ef97660633d9a5ae2c0acbcd1c379a9eea04dc96b9e12",
    str(
        D / "sources.json"
    ): "2264b4f43a4d95c5043f97e832fedab9e6159b04ce5a2a690c9e14b8c68f0c2c",
    str(
        c.E / "training.json"
    ): "2ce318888d859f7f13a87c11b5bf0a06a368e3361e774f102b56986686ae1d37",
}


def materials():
    c.verify(PINS)
    public = c.read(qa.OUT / "reservation.json")
    dialogue = c.read(D / "sources.json")
    raw = {
        str(qa.RAW / name): public["source_files"][name]
        for name in ("arc.parquet", "mgsm_en.tsv", "mgsm_zh.tsv")
    }
    assert all(qa.FILES[Path(k).name] == v for k, v in raw.items())
    pins = {
        **PINS,
        **raw,
        str(qa.OUT / "overlap.json"): public["overlap"],
        str(qa.WORK / "inputs.json"): public["inputs"],
        str(Q): dialogue["inputs"],
        **c.common(),
        **c.pins(
            [
                C / "selection.py",
                "research/public_qa_data.py",
                "equisymbol/visual_trace.py",
                c.R / "corpus.py",
                *device.DEVICE_CODE,
            ]
        ),
    }
    c.verify(pins)
    return pins


def stem(options, question):
    return (
        question
        + "\n"
        + "\n".join(
            f"{k}. {v}" for k, v in zip(options["label"], options["text"], strict=True)
        )
        + "\nAnswer with the choice label alone."
    )


def problems():
    before = {
        r["id"]: r["prompt"]
        for r in c.read(qa.WORK / "inputs.json")
        if r["task"] in ("mgsm", "arc")
    }
    assert len(before) == 220
    excluded = c.read(qa.OUT / "overlap.json")["matches"]
    ids = c.read(D / "sources.json")["ifeval_ids"]
    arc = pq.read_table(
        qa.RAW / "arc.parquet", columns=["id", "question", "choices"], use_threads=False
    ).to_pylist()

    def maths(lang):
        with (qa.RAW / f"mgsm_{lang}.tsv").open() as f:
            return [line.split("\t", 1)[0] for line in f]

    for row in arc:
        i = "arc/" + row["id"]
        if i in excluded:
            continue
        q = row["question"]
        s = stem(row["choices"], q)
        assert before.get(i, s) == s
        yield i, s, [q], i in before
    for j, (q, en) in enumerate(zip(maths("zh"), maths("en"), strict=True)):
        i = f"mgsm/{j}"
        if i in excluded:
            continue
        s = q + "\n请简要列出计算过程，最后一行只写最终数值。"
        assert before.get(i, s) == s
        yield i, s, [q, en], i in before
    follow = c.read(Q)
    assert [r["id"] for r in follow] == ids
    for r in follow:
        yield r["id"], r["prompt"], [], True


def clean(s):
    return "".join(c.normalize(s).split())


def matches(items, training):
    """Check equality or full containment inside a training field, including aliases."""
    forms = {i: set(map(clean, [s, *aliases])) for i, s, aliases, old in items}
    if any("" in f for f in forms.values()):
        raise ValueError("Empty item")
    # Exact search. The concatenation delimiter is absent from every prompt.
    assert all("\0" not in s for f in forms.values() for s in f)
    fields = []
    for row in training:
        for key in ("page", "question", "answer"):
            if row.get(key):
                fields.append(clean(row[key]))
    alltext = "\0".join(fields)
    return {i for i, f in forms.items() if any(s in alltext for s in f)}


def info(req):
    assert req is not None
    return dict(
        n=len(req.ids),
        tokens=c.digest(c.orjson.dumps(req.ids)),
        grid=[list(p.grid) for p in req.planes],
        pixels=[
            c.digest(p.values.contiguous().view(torch.uint8).numpy().tobytes())
            for p in req.planes
        ],
    )


def present(proc, s, view, png=None):
    if view not in VIEWS or (view == "picture") != (png is not None):
        raise ValueError(view)
    return prompt.request(proc, s if png is None else png, as_picture=png is not None)


def render(proc, s, archive, seen):
    views = dict(typed=info(present(proc, s, "typed")), picture=None)
    value = prompt.drawable(s)
    if not ink.supported(value):
        return views, None, None
    im = ink.snapshot(value)
    dst = BytesIO()
    im.save(dst, format="PNG")
    b = dst.getvalue()
    h = c.digest(b)
    if h not in seen:
        archive.writestr(ZipInfo(h + ".png"), b)
        seen.add(h)
    views["picture"] = info(present(proc, s, "picture", b))
    return views, h, ink.visual_hash(im)


def build():
    start = c.start()
    pins = materials()
    proc = device.pp.processor()
    items = list(problems())
    assert len(items) == len({i for i, *_ in items}) == sum(COUNTS.values())
    overlap = matches(items, corpus.training(PINS[str(c.E / "training.json")]))
    fail = Counter()
    seen = set()
    panel = []
    W.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=W) as tmp:
        src = Path(tmp) / "sources"
        src.mkdir()
        with ZipFile(src / FILES[1], "w") as z:
            for j, (i, s, aliases, old) in enumerate(items):
                t = i.split("/", 1)[0]
                d, h, im = render(proc, s, z, seen)
                if not h:
                    fail[t] += 1
                panel.append(
                    dict(
                        i=j,
                        id=i,
                        task=t,
                        text=s,
                        wording=c.digest(s),
                        previous=old,
                        overlap=i in overlap,
                        aliases=list(map(c.digest, aliases)),
                        views=d,
                        png=h,
                        visual=im,
                        limit=LIMIT[t],
                    )
                )
                if not j % 100:
                    print("inputs", j, c.cost(start)["wall_s"], flush=True)
        assert Counter(x["task"] for x in panel) == COUNTS
        assert Counter(x["task"] for x in panel if x["previous"]) == dict(
            arc=120, mgsm=100, ifeval=64
        )
        files = {
            FILES[0]: c.rows(src / FILES[0], panel),
            FILES[1]: c.sha(src / FILES[1]),
        }
        output = {"overlap": {x["id"]: x["wording"] for x in panel if x["overlap"]}}
        c.verify(pins)
        src.rename(W / "sources")
    record = dict(
        bindings=pins,
        files=files,
        cohort=COUNTS,
        previous=dict(arc=120, mgsm=100, ifeval=64),
        unique_png=len(seen),
        unprintable=fail,
        covered={
            t: sum(x["task"] == t and x["png"] is not None for x in panel)
            for t in LIMIT
        },
        tasks={
            t: {
                v: [min(seq), max(seq)]
                for v in VIEWS
                if (
                    seq := [
                        x["views"][v]["n"]
                        for x in panel
                        if x["task"] == t and x["views"][v]
                    ]
                )
            }
            for t in LIMIT
        },
        order=c.digest(
            c.orjson.dumps([(x["id"], x["wording"], x["png"]) for x in panel])
        ),
        cost=c.cost(start),
        **output,
    )
    print("sources", c.save(E / "sources.json", record))


def restore(pin):
    receipt = c.read(E / "sources.json", pin)
    c.verify(receipt["bindings"])
    assert set(receipt["files"]) == set(FILES) and receipt["bindings"] == materials()
    folder = W / "sources"
    panel = list(c.consume(folder / FILES[0], receipt["files"][FILES[0]]))
    assert Counter(r["task"] for r in panel) == COUNTS
    assert [r["i"] for r in panel] == list(range(len(panel)))
    return panel, c.check(folder / FILES[1], receipt["files"][FILES[1]])


if __name__ == "__main__":
    if sys.argv[1:] != [PINS[str(E / "protocol.md")]]:
        raise ValueError("Need signed protocol")
    build()
