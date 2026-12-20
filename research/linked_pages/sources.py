"""Assemble photographed pages. Evaluation receipts use only the image column."""

from collections import Counter, defaultdict
from zipfile import ZipFile
import sys

from PIL import Image
from pyarrow.parquet import ParquetFile

from equisymbol.visual_dialogue import ink, prompt, mixed
from radial.stream_folio import Glyph
from research.visual_dialogue import corpus

from .download import c, W, E, R, paths, manifest
from . import messages as m, science

DOMAIN = "two-images/1200387/"
OUT = E / "sources.json"
HOLD = ("validation", "test")
DATA = ("questions.jsonl.gz", "training.jsonl.gz", "cards.zip")
BODY = [R / p for p in ("sources.py", "messages.py", "download.py", "science.py")]
NAMES = dict(reading=512, book=256, charts=128, science=128)
LINKS = ("train", *NAMES)


def reduce_photo(image, longer=1280):
    w, h = image.size
    if max(w, h) <= longer:
        return image
    scale = longer / max(w, h)
    return image.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
    )


def stack(top, body):
    """Paste complete images without clipping, including all page margins."""
    w = max(top.width, body.width)
    card = Image.new("RGB", (w, top.height + 12 + body.height), "white")
    card.paste(top, (0, 0))
    card.paste((180, 184, 186), (0, top.height + 5, w, top.height + 7))
    card.paste(body, (0, top.height + 12))
    return card


def source_records(split):
    # Row identifiers never travel with the marks.
    fields = ["image"]
    if split == "train":
        fields.append("ground_truth")
    i = 0
    for file in paths(split):
        for batch in ParquetFile(file).iter_batches(
            batch_size=4, columns=fields, use_threads=False
        ):
            for x in batch.to_pylist():
                raw = x["image"]["bytes"]
                image = ink.photo(raw)
                rec = dict(
                    id=f"{split}/{i}",
                    raw=c.digest(raw),
                    original=ink.visual_hash(image),
                    dimensions=list(image.size),
                )
                if split == "train":
                    rec["answer"] = m.readable_total(c.orjson.loads(x["ground_truth"]))
                else:
                    assert set(x) == {"image"}
                yield rec, reduce_photo(image)
                i += 1
    assert i == ({"train": 800, "test": 100, "validation": 100}[split])


def order(records, split):
    # Stable order resolves pixel ties by original source position.
    return sorted(records, key=lambda r: c.digest(DOMAIN + split + "/" + r["original"]))


def adjacent(ordered):
    """Pair adjacent entries, putting equal-pixel cases back at the front."""
    todo = list(ordered)
    pairs = []
    unused = []
    while todo:
        first = todo.pop(0)
        j = next((j for j, r in enumerate(todo) if r["image"] != first["image"]), None)
        if j is None:
            unused.extend([first, *todo])
            break
        pairs.append([first, todo.pop(j)])
    return pairs, unused


class Bank:
    """One EQG stream per physical card. Composition uses the reloaded cells."""

    def __init__(self, z):
        self.z = z
        self.img = {}
        self.physical = Counter()

    def store(self, rec, image):
        visible = ink.visual_hash(image)
        if visible not in self.img:
            g = Glyph.from_image(image)
            page = mixed.splice(g)
            raw = page.assets()
            restored = mixed.reading.restore(raw)
            if page != restored or mixed.runs(restored) != (g,):
                raise ValueError("The reloaded cell does not preserve its pixels")
            packet = raw["glyphs.eqg"]
            key = c.digest(packet)
            self.z.writestr(key + ".eqg", packet)
            self.img[visible] = (key, g.digest)
            self.physical.update(cells=1, pixels=g.width * g.height, bytes=len(packet))
        key, glyph = self.img[visible]
        return dict(**rec, image=visible, card=key, glyph=glyph, size=list(image.size))


def make(topic, language, cluster, items, part):
    return dict(
        task=topic, language=language, cluster=cluster, pages=items, section=part
    )


def receipts(bank, held, unique, stats):
    blocked = set()
    for split in HOLD:
        batch = []
        for rec, pic in source_records(split):
            count = bank.store(rec, pic)
            batch.append(count)
        pairs, unused = adjacent(order(batch, split))
        prior = len({r["original"] for r in batch} & blocked)
        blocked.update(r["original"] for r in batch)
        stats[split] = dict(
            images=len(batch),
            distinct=len({r["original"] for r in batch}),
            image_reuse=prior,
            scaled=sum(r["size"] != r["dimensions"] for r in batch),
            pairs=len(pairs),
            unpaired=[r["id"] for r in unused],
            distinct_inputs=len({r["image"] for r in batch}),
        )
        unique.update(r["image"] for r in batch)
        for j, pair in enumerate(pairs):
            for lang in ("en", "zh"):
                held.append(make(split, lang, f"{split}/{j}", pair, "pair"))
        for r in batch:
            for lang in ("en", "zh"):
                held.append(make(split, lang, r["id"], [r], "single"))
    return blocked


def earlier(groups, images, bank, held, unique, stats):
    for task in ("reading", "book"):
        families = defaultdict(list)
        for item in groups:
            if item["task"] == task:
                families[item["family"]].append(item)

        def key(f):
            return c.digest(DOMAIN + task + "/" + f)

        family_keys = sorted(families, key=key)
        n = 0
        for language in ("en", "zh") if task == "reading" else ("both",):
            ordered = [
                f
                for f in family_keys
                if language == "both" or families[f][0]["language"] == language
            ]
            assert len(ordered) % 2 == 0
            for f, g in zip(ordered[::2], ordered[1::2], strict=True):
                assert len(families[f]) == len(families[g]) == 2
                sort_by = "slot" if task == "reading" else "language"
                sides = [sorted(families[k], key=lambda r: r[sort_by]) for k in (f, g)]
                for a, b in zip(*sides, strict=True):
                    assert a["language"] == b["language"] and a[sort_by] == b[sort_by]
                    cards = []
                    for item in (a, b):
                        layers = []
                        for k in ("question_rgb", "page_rgb"):
                            rgb = item[k]
                            img = ink.photo(images.read(rgb + ".png"))
                            assert ink.visual_hash(img) == rgb
                            layers.append(img)
                        ref = {
                            k: item[k]
                            for k in (
                                "id",
                                "family",
                                "page_rgb",
                                "question_rgb",
                                "slot",
                            )
                        }
                        cards.append(bank.store(ref, stack(*layers)))
                    unique.update(r["image"] for r in cards)
                    assert cards[0]["image"] != cards[1]["image"]
                    held.append(
                        make(
                            task,
                            a["language"],
                            task + "/" + c.digest(f + "/" + g),
                            cards,
                            "pair",
                        )
                    )
                    n += 1
        assert n == len(families) == (256 if task == "reading" else 64)
        stats[task] = dict(
            pages=n, questions=2 * n, clusters=n // 2, paired_questions=n
        )


def exam(training, bank, held, unique, stats):
    sheet, counts = science.rows(training)
    cards = []
    for index, text in sheet:
        pixels = ink.snapshot(prompt.drawable(text))
        rec = dict(id=f"exam/{index}", surface=c.digest(text))
        item = bank.store(rec, pixels)
        unique.add(item["image"])
        cards.append(item)
    pairs, unused = adjacent(cards)
    stats["exam"] = dict(**counts, pairs=len(pairs), unpaired=[x["id"] for x in unused])
    assert len(pairs) == 128 and not unused
    for i, p in enumerate(pairs):
        held.append(make("exam", "en", f"exam/{i}", p, "pair"))


def photo_training(bank, unique, blocked, stats):
    drops = Counter()
    pool = []
    seen = set()
    for rec, pic in source_records("train"):
        if rec["original"] in blocked or ink.visual_hash(pic) in unique:
            drops["overlap"] += 1
        elif rec["original"] in seen:
            drops["repeated"] += 1
        elif not rec["answer"] or len(m.lines(rec["answer"])) != 1:
            drops["no_unique_amount"] += 1
        else:
            seen.add(rec["original"])
            pool.append(bank.store(rec, pic))
    stats["train"] = dict(available=len(pool), rejected=drops)
    return pool


def make_pairs(pool, cycles):
    """No repeated unordered pair, identical page, identical label or silent wrap."""
    used = set()
    for k in range(cycles):
        bag = sorted(pool, key=lambda x: c.digest(DOMAIN + f"exposure/{k}/" + x["id"]))
        while bag:
            a = bag.pop()
            for j in reversed(range(len(bag))):
                b = bag[j]
                key = tuple(sorted((a["id"], b["id"])))
                if (
                    key in used
                    or a["image"] == b["image"]
                    or m.normalize(a["answer"]) == m.normalize(b["answer"])
                ):
                    continue
                used.add(key)
                yield [a, bag.pop(j)]
                break


def language(x):
    if x["task"] == "book":
        return "zh" if x["question"].startswith("查阅词") else "en"
    if x["task"] == "reading" and x["source"] in {"DRCD", "DuReader", "CMRC"}:
        return "zh"
    return "en"


def render(r):
    ask = ink.snapshot(
        prompt.drawable(r["question"]), serif=not r["serif"], damage=r["damage"]
    )
    if "file" in r:
        src = ink.snapshot(c.check(r["file"], r["photo"]).read_bytes())
    else:
        src = ink.snapshot(
            prompt.drawable(r["page"]), serif=r["serif"], damage=r["damage"]
        )
    return stack(ask, src)


def more(training, task, bank, unique, stats):
    already = set()
    data = defaultdict(list)
    targets = ("en", "zh") if task in ("reading", "book") else ("en",)
    # The register counts pairs. Each pair needs two distinct families.
    limit = 2 * NAMES[task] // len(targets)
    drops = Counter()
    source = [(i, r) for i, r in enumerate(training) if r["task"] == task]
    source.sort(key=lambda p: c.digest(DOMAIN + "reuse/" + str(p[0])))
    for i, x in source:
        lang = language(x)
        if len(data[lang]) == limit:
            if all(len(data[tag]) == limit for tag in targets):
                break
            continue
        family = x.get("family", x.get("photo"))
        if family in already:
            drops["repeated_family"] += 1
            continue
        y = x["answer"].strip()
        if not y or len(m.lines(y)) != 1 or len(y) > 32 or len(y.encode()) > 72:
            drops["long_or_multiline"] += 1
            continue
        current = data[lang]
        if len(current) % 2 and m.normalize(y) == m.normalize(current[-1]["answer"]):
            drops["same_response"] += 1
            continue
        image = render(x)
        pix = ink.visual_hash(image)
        if pix in unique or (len(current) % 2 and pix == current[-1]["image"]):
            drops["pixels"] += 1
            continue
        rec = dict(id="source/" + str(i), family=family, answer=y)
        current.append(bank.store(rec, image))
        already.add(family)
    result = []
    for lang in targets:
        cards = data[lang]
        if len(cards) != limit:
            raise ValueError((task, lang, len(cards), limit))
        for i in range(0, limit, 2):
            result.append((lang, cards[i : i + 2]))
    assert len(result) == NAMES[task]
    stats[task] = dict(
        candidates=len(source), unique_families=len(already), skipped=drops
    )
    return result


def fitting(training, photos, bank, unique, stats):
    rows = []
    for task in LINKS:
        if task == "train":
            from itertools import islice

            group = [
                (("en", "zh")[i % 2], pair)
                for i, pair in enumerate(islice(make_pairs(photos, 4), 1024))
            ]
            assert len(group) == 1024
        else:
            group = more(training, task, bank, unique, stats)
        for i, (lang, pair) in enumerate(group):
            style = int(c.digest(DOMAIN + task + "/style/" + str(i))[:16], 16) % 16
            rows.append(
                dict(
                    task=task,
                    language=lang,
                    style=style,
                    pages=pair,
                    id=f"{task}/pair/{i}",
                )
            )
    assert len(rows) == 2048
    stats["pairs"] = Counter(x["task"] + "/" + x["language"] for x in rows)
    stats["photo_addresses"] = len(
        {r["original"] for x in rows if x["task"] == "train" for r in x["pages"]}
    )
    stats["styles"] = Counter(x["style"] for x in rows)
    return sorted(rows, key=lambda r: c.digest(DOMAIN + "plan/" + r["id"]))


def read(pin):
    result = c.read(OUT, pin)
    c.verify(result["bindings"])
    return result


def inputs(pin, key):
    result = read(pin)
    i = ("held", "fit").index(key)
    rows = list(c.consume(W / DATA[i], result["files"][DATA[i]]))
    assert len(rows) == result[key]["items"]
    return rows, c.check(W / DATA[-1], result["files"][DATA[-1]])


def public(item):
    row = {k: item[k] for k in ("task", "language", "cluster", "section", "index")}
    row["pages"] = [
        {k: p[k] for k in ("id", "image", "card", "glyph")} for p in item["pages"]
    ]
    return row


def main(download, enroll, method, train, panel):
    tick = c.start()
    if OUT.exists():
        raise FileExistsError(OUT)
    d = manifest(download)
    bindings = {
        str(E / "distribution.json"): download,
        str(E / "sources.md"): enroll,
        str(E / "learning.md"): method,
        str(c.E / "training.json"): train,
        str(c.E / "panel.json"): panel,
        **c.common(),
        **c.pins(BODY + [c.M / "mixed.py", c.M / "reading.py", c.R / "corpus.py"]),
        **d["bindings"],
    }
    c.verify(bindings)
    training = corpus.training(train)
    cards = c.roster(panel)
    science.fetch()
    held = []
    unique = set()
    a, b = {}, {}
    W.mkdir(exist_ok=True, parents=True)
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=W) as tmp:
        from pathlib import Path

        tmp = Path(tmp)
        with ZipFile(tmp / DATA[-1], "x") as z:
            bank = Bank(z)
            blocked = receipts(bank, held, unique, a)
            print("CORD", len(held), c.cost(tick)["wall_s"], flush=True)
            exam(training, bank, held, unique, a)
            print("SciQ", len(held), c.cost(tick)["wall_s"], flush=True)
            with ZipFile(c.frames(panel)) as frame:
                earlier(cards, frame, bank, held, unique, a)
            print("Archive", len(held), c.cost(tick)["wall_s"], flush=True)
            photos = photo_training(bank, unique, blocked, b)
            print(
                "Training photographs", len(photos), c.cost(tick)["wall_s"], flush=True
            )
            fit = fitting(training, photos, bank, unique, b)
            print("Training pairs", len(fit), c.cost(tick)["wall_s"], flush=True)
        for i, r in enumerate(held):
            r["index"] = i
            assert all("answer" not in x for x in r["pages"])
        assert all(p["image"] not in unique for r in fit for p in r["pages"])
        c.rows(tmp / DATA[0], held)
        c.rows(tmp / DATA[1], fit)
        files = {name: c.sha(tmp / name) for name in DATA}
        for name in DATA:
            if (W / name).exists():
                raise FileExistsError(W / name)
        for name in DATA:
            (tmp / name).rename(W / name)
    result = dict(
        bindings=bindings,
        held=dict(items=len(held), statistics=a),
        fit=dict(items=len(fit), statistics=b),
        roster=[public(x) for x in held],
        pictures=bank.physical,
        files=files,
        cost=c.cost(tick),
    )
    print(c.save(OUT, result), a, b, result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
