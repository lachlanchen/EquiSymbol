"""Freeze oriented images, actual language requests and prior chart exposure.

The projected test schema omits 'label'. Only the downstream release reader
can join scored answers. FIT contributes pictures, never the target words.
"""

from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pyarrow.parquet as pq

from equisymbol.visual_dialogue import ink, mixed as m, prompt, reading
from radial.stream_folio import Glyph, png
from research.mixed_reading import sources as previous
from research.visual_dialogue import common as c, corpus

E = c.BASE / "predictable-marks"
W = c.HOME / "predictable-marks"
R = Path("research/predictable_marks")
MODEL = c.M / "residual_grid.py"
SEED = 1200386
ASSET = Path("evidence/multimodal/assets.json")
BUDGET = {
    "charts": 1024,
    "science": 512,
    "formation": 512,
    "reading": 1024,
    "book": 512,
    "translate": 512,
}
BENCHMARKS = {"charts": 2500, "mixed": 487}
MODES = ("full", "grid", "linear", "predict", "small", "displaced")
CALL = "\nGive only the short answer, without an explanation."
DECISIONS = 48
DRAWINGS = W / "fit.zip"
TRAIN = W / "fit.jsonl.gz"
QUESTIONS = W / "charts.jsonl.gz"
PACKETS = W / "charts.zip"


def verified(name, pin):
    if not pin or len(pin) != 64:
        raise ValueError("Require the sealed upstream digest")
    info = c.read(E / (name + ".json"), pin)
    c.verify(info["bindings"])
    return info


def check_new(*files):
    for f in files:
        if f.exists():
            raise FileExistsError(f)
        f.parent.mkdir(parents=True, exist_ok=True)


def source(pin):
    distribution = c.read(ASSET, pin)["chart"]["files"]
    (item,) = [r for r in distribution if Path(r["file"]).name.startswith("test-")]
    return c.check(c.ML / "chart" / Path(item["file"]).name, item["sha256"])


def candidates(table):
    columns = ["image", "query", "human_or_machine"]
    data = pq.ParquetFile(table)
    meta = c.orjson.loads(data.schema_arrow.metadata[b"huggingface"])["info"][
        "features"
    ]
    groups = meta["human_or_machine"]["names"]
    assert (
        groups == ["human", "machine"]
        and data.metadata.num_rows == BENCHMARKS["charts"]
    )
    for batch in data.iter_batches(96, columns=columns, use_threads=False):
        assert batch.column_names == columns
        for r in batch.to_pylist():
            image = r["image"]["bytes"]
            q = r["query"]
            assert image and q and r["human_or_machine"] in (0, 1)
            yield dict(
                raw=image,
                text=q,
                category=groups[r["human_or_machine"]],
                question=c.digest(q),
                photo=c.digest(image),
                group=ink.visual_hash(ink.photo(image)),
            )


def donor(records, i):
    for offset in range(1, len(records)):
        j = (i + offset) % len(records)
        if records[i]["group"] != records[j]["group"]:
            return j
    raise ValueError("No other chart")


def packet(picture, text):
    try:
        q = m.splice(picture, text + CALL)
    except ValueError as e:
        return dict(status="rejected", reason=str(e)), None
    data = q.assets()
    copy = reading.restore(data)
    assert q == copy and ink.visual_hash(
        m.rectangle(copy.glyphs.cells[0])
    ) == ink.visual_hash(ink.photo(picture))
    raw = data["glyphs.eqg"]
    return dict(status="ok", sha=c.digest(raw)), raw


def add(z, done, items, i, j):
    r, raw = packet(items[j]["raw"], items[i]["text"])
    if raw and r["sha"] not in done:
        done.add(r["sha"])
        z.writestr(r["sha"] + ".eqg", raw)
    return r


def charts(rows, base, prior):
    known = set()
    with ZipFile(base / PACKETS.name, "x") as archive:
        for i, x in enumerate(rows):
            j = donor(rows, i)
            y = rows[j]
            yield dict(
                id=i,
                donor_id=j,
                donor_group=y["group"],
                **{k: x[k] for k in ("question", "category", "photo", "group")},
                overlap=sorted(prior[x["group"]]),
                original=add(archive, known, rows, i, i),
                donor=add(archive, known, rows, i, j),
            )


def load_previous(pin):
    pictures = set()
    for r, data in previous.inputs(pin):
        if data is not None:
            value = reading.restore({"glyphs.eqg": data})
            known = [x for x in m.runs(value) if isinstance(x, Glyph)]
            assert len(known) == len(r["placements"])
            pictures.update(ink.visual_hash(m.rectangle(g)) for g in known)
    return pictures


def image(r):
    if r.get("file"):
        return ink.snapshot(c.check(r["file"], r["photo"]).read_bytes())
    return ink.snapshot(
        prompt.drawable(r["page"]), serif=r["serif"], damage=r["damage"]
    )


def teaching(records, prior):
    counts = Counter()
    photos = set()
    for i, r in enumerate(records):
        task = r["task"]
        if task not in BUDGET:
            continue
        if task != "charts" and counts[task] >= BUDGET[task]:
            continue
        pic = image(r)
        shape = ink.visual_hash(pic)
        if task == "charts":
            prior[shape].add("supervised")
        if shape in photos or counts[task] >= BUDGET[task]:
            continue
        photos.add(shape)
        counts[task] += 1
        yield dict(id=i, task=task, group=shape), pic


def reserve(pictures, blocked, base):
    sizes = Counter(x["task"] for x, _ in pictures)
    index = Counter()
    with ZipFile(base / DRAWINGS.name, "x") as archive:
        for x, img in pictures:
            name = x["task"]
            index[name] += 1
            split = (
                "train"
                if index[name] <= sizes[name] - ceil(sizes[name] / 10)
                else "check"
            )
            if x["group"] in blocked:
                yield dict(x, split=split, blocked=True)
                continue
            raw = png(img)
            sha = c.digest(raw)
            archive.writestr(sha + ".png", raw)
            yield dict(x, split=split, blocked=False, png=sha)


def old_panels(pin):
    prior = defaultdict(set)
    for r in c.roster(pin):
        if r["task"] == "chart":
            key = r["photo"]
            doc = c.check(c.ML / "images" / key, key)
            digest = ink.visual_hash(ink.photo(doc.read_bytes()))
            assert digest == r["page_rgb"]
            prior[digest].add(r["subset"])
    return prior


def packets(pin, name, swap=False):
    info = verified("sources", pin)
    if name == "mixed":
        yield from previous.inputs(info["mixed"], swap)
    elif name == "charts":
        with ZipFile(c.check(PACKETS, info["packets"])) as z:
            for item in c.consume(QUESTIONS, info["questions"]):
                rec = item["donor" if swap else "original"]
                if rec["status"] != "ok":
                    yield item, None
                else:
                    raw = z.read(rec["sha"] + ".eqg")
                    assert c.digest(raw) == rec["sha"]
                    yield item, raw
    else:
        raise KeyError(name)


def overlaps(rows):
    ans = {}
    for which in sorted({k for r in rows for k in r["overlap"]}):
        sub = [x for x in rows if which in x["overlap"]]
        ans[which] = dict(questions=len(sub), charts=len({x["group"] for x in sub}))
    return ans


def stats(data):
    by_task = {}
    for name, goal in BUDGET.items():
        rows = [r for r in data if r["task"] == name]
        eligible = [r for r in rows if not r["blocked"]]
        by_task[name] = dict(
            requested=goal,
            found=len(rows),
            excluded=len(rows) - len(eligible),
            training=sum(r["split"] == "train" for r in eligible),
            held=sum(r["split"] == "check" for r in eligible),
        )
    return by_task


def run(protocol, method, images, train, panel, mixed):
    start = c.start()
    out = E / "sources.json"
    check_new(out, TRAIN, DRAWINGS, PACKETS, QUESTIONS)
    files = (
        c.common()
        | c.pins(
            [R / "sources.py", c.R / "corpus.py", c.R / "prepare.py", *previous.BASE]
        )
        | {
            str(E / "protocol.md"): protocol,
            str(E / "method.md"): method,
            str(c.E / "training.json"): train,
            str(c.E / "panel.json"): panel,
            str(ASSET): images,
            str(previous.E / "sources.json"): mixed,
        }
    )
    c.verify(files)
    test = source(images)
    items = list(candidates(test))
    assert len(items) == 2500
    mixed_photos = load_previous(mixed)
    protected = {x["group"] for x in items}
    print("originals", len(protected), len(mixed_photos), flush=True)
    prior = old_panels(panel)
    with TemporaryDirectory(dir=W) as tmp:
        base = Path(tmp)
        fit = list(
            reserve(
                list(teaching(corpus.training(train), prior)),
                protected | mixed_photos,
                base,
            )
        )
        counts = stats(fit)
        print("training", counts, flush=True)
        n = sum(v["training"] for v in counts.values())
        held = sum(v["held"] for v in counts.values())
        assert n >= 3200 and held > 0 and len(fit) == len({x["group"] for x in fit})
        ledger = c.rows(base / TRAIN.name, fit)
        tests = list(charts(items, base, prior))
        assert len(tests) == len(items) and all(
            x["group"] != x["donor_group"] for x in tests
        )
        questions = c.rows(base / QUESTIONS.name, tests)
        assert list(c.consume(base / QUESTIONS.name, questions)) == tests
        for filename in (DRAWINGS, PACKETS):
            with ZipFile(base / filename.name) as archive:
                assert len(archive.namelist()) == len(set(archive.namelist()))
                for path in archive.namelist():
                    assert c.digest(archive.read(path)) == Path(path).stem
        c.verify(files)
        for f in (TRAIN, DRAWINGS, QUESTIONS, PACKETS):
            (base / f.name).rename(f)
    record = dict(
        bindings=files,
        table=c.sha(test),
        questions=questions,
        training=ledger,
        mixed=mixed,
        packets=c.sha(PACKETS),
        drawings=c.sha(DRAWINGS),
        eligible=n,
        held=held,
        tasks=counts,
        charts=dict(
            n=len(tests),
            distinct=len(protected),
            overlaps=overlaps(tests),
            groups=Counter(x["category"] for x in tests),
            statuses={
                tag: Counter(x[tag]["status"] for x in tests)
                for tag in ("original", "donor")
            },
        ),
        other_pictures=len(mixed_photos),
        cost=c.cost(start),
    )
    print("source", c.save(out, record), record["charts"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
