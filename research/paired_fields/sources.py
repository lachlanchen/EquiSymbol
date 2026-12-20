"""Publish page and question addresses. Never request a held receipt entity column."""

from collections import Counter
from io import BytesIO
import json
import struct
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from . import download
from .study import R, W, DESIGN, begin, close, plan, c, pages, digest, clean

BANK = W / "inventory"
COLS = ("date", "total")
LANGS = ("en", "zh", "es", "de")
PARAGRAPHS = DESIGN[str(pages.E / "sources.json")]
ARTICLE_COUNTS = {"en": 128, "zh": 82, "es": 64, "de": 64}


def physical(blob):
    with Image.open(BytesIO(blob)) as pic:
        rgb = ImageOps.exif_transpose(pic).convert("RGB")
    return c.digest(struct.pack("<II", *rgb.size) + rgb.tobytes())


def records(split):
    import pyarrow.parquet as pq

    if split not in ("train", "test"):
        raise ValueError("No such split")
    cols = ["image", "key"]
    if split == "train":
        cols += ["entities." + k for k in COLS]
    path = download.corpus(split)
    pf = pq.ParquetFile(path)
    ordinal = 0
    for part in pf.iter_batches(batch_size=8, columns=cols, use_threads=False):
        for rec in part.to_pylist():
            if split == "test" and set(rec) != {"image", "key"}:
                raise ValueError("Test metadata entered the inputs")
            data = rec["image"]["bytes"]
            raw = rec.get("entities")
            meta = dict(
                key=c.digest(str(rec["key"])), ordinal=ordinal, blob=c.digest(data)
            )
            if split == "train":
                meta["fields"] = [raw[k] for k in COLS]
            yield meta, data
            ordinal += 1
    if ordinal != pf.metadata.num_rows:
        raise ValueError("Short SROIE file")


def sheets(split):
    out = []
    for meta, data in records(split):
        out.append(dict(meta, rgb=physical(data)))
    return out


def passages(part):
    if part not in ("training", "panel"):
        raise ValueError("The collector can open sources and fit data only")
    listing = c.read(pages.E / "sources.json", PARAGRAPHS)
    return c.consume(pages.W / (part + ".jsonl.gz"), listing["private"][part])


def page_rows(train):
    for item in passages("training" if train else "panel"):
        q = item["questions"]
        if len(q) != 2 or not train and any(set(s) != {"ask", "id"} for s in q):
            raise ValueError("Incorrect question fields")
        meta = dict(key=item["key"], lang=item["lang"], questions=[v["id"] for v in q])
        if train:
            meta["fields"] = [item["page"][slice(*s["sites"][0])] for s in q]
        yield meta


def valid(values, alphabet, is_form):
    if len(values) != 2:
        return False
    for v in values:
        if (
            not v
            or not clean(v)
            or len(v.splitlines()) != 1
            or len(alphabet.encode(v)) > 24
            or (is_form and (not any(a.isdecimal() for a in v) or len(v) > 24))
        ):
            return False
    return True


def group(topic, lang, a, b):
    key = digest("pair", topic, a["key"], b["key"])
    return dict(topic=topic, lang=lang, key=key, images=[a, b])


def unique(inventory, split, stats):
    found = {}
    for r in inventory:
        tag = r["rgb"]
        if tag not in found:
            found[tag] = r
    stats[split + "_files"] = len(inventory)
    stats[split + "_duplicates"] = len(inventory) - len(found)
    if len(set(t["key"] for t in found.values())) != len(found):
        raise ValueError("SROIE key collision")
    return found


def receipt_plan(train, test, codec, *, n=512):
    counts = Counter()
    seen = unique(test, "test", counts)
    pool = unique(train, "train", counts)
    counts["exact_overlap"] = len(pool.keys() & seen.keys())
    usable = {
        p: t
        for p, t in pool.items()
        if p not in seen and valid(t["fields"], codec, True)
    }
    counts["usable"] = len(usable)
    fitting = []
    held = []
    pairs = set()
    for lap in range(64):
        order = sorted(usable, key=lambda h: digest("train", lap, h))
        for a, b in zip(order[::2], order[1::2]):
            if len(fitting) >= n:
                break
            pair = tuple(sorted((a, b)))
            if pair in pairs:
                counts["repeated_pair"] += 1
                continue
            if not separate(usable[a], usable[b]):
                counts["ambiguous"] += 1
                continue
            pairs.add(pair)
            fitting.append(group("form", LANGS[len(fitting) % 2], usable[a], usable[b]))
        if len(fitting) == n:
            break
    if len(fitting) != n:
        raise ValueError("Not enough distinct forms")
    order = sorted(seen, key=lambda h: digest("test", h))
    for a, b in zip(order[::2], order[1::2]):
        for lang in LANGS[:2]:
            held.append(group("form", lang, seen[a], seen[b]))
    left = seen[order[-1]] if len(order) % 2 else None
    counts["pairs"] = len(held) // 2
    return fitting, held, dict(counts=dict(counts), left=left)


def separate(a, b):
    return len(set(map(clean, a["fields"] + b["fields"]))) == 4


def text_plan(codec):
    train = list(page_rows(True))
    inference = list(page_rows(False))
    fit = []
    held = []
    for lang in LANGS:
        for mode, items in (("train", train), ("test", inference)):
            row = [r for r in items if r["lang"] == lang]
            if mode == "test" and len(row) != ARTICLE_COUNTS[lang]:
                raise ValueError(lang)
            row.sort(key=lambda p: digest("article", lang, mode, p["key"]))
            pairs = 0
            for a, b in zip(row[::2], row[1::2]):
                if mode == "train":
                    if not (
                        separate(a, b)
                        and all(valid(v["fields"], codec, False) for v in (a, b))
                    ):
                        continue
                    fit.append(group("passage", lang, a, b))
                    pairs += 1
                    if pairs == 256:
                        break
                else:
                    held.append(group("passage", lang, a, b))
            if mode == "train" and pairs != (256 if lang in LANGS[:2] else 0):
                raise ValueError("Not enough passage pairs")
    return fit, held


def stamp(rows):
    return c.digest(
        json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    )


def enroll():
    from radial.ilm.tokens import partner_bytes, QWEN

    tick = begin("sources")
    pins = plan(R / "sources.py", R / "download.py", "radial/ilm/tokens.py")
    if BANK.exists():
        raise FileExistsError(BANK)
    codec = partner_bytes()
    t, h, forms = receipt_plan(sheets("train"), sheets("test"), codec)
    u, i = text_plan(codec)
    training = sorted(t + u, key=lambda r: digest("fit", r["key"]))
    panel = h + i
    assert len(training) == 1024 and len(set(r["key"] for r in training)) == 1024
    assert len(i) == 169 and len({(r["key"], r["lang"]) for r in panel}) == len(panel)
    assert all("fields" not in v for r in panel for v in r["images"])
    for subset in (training, panel):
        for r in subset:
            if len({a["key"] for a in r["images"]}) != 2:
                raise ValueError("Same picture twice")
    prior = set(a["key"] for r in training for a in r["images"])
    assert not prior.intersection(a["key"] for r in panel for a in r["images"])
    W.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=W) as step:
        from pathlib import Path

        d = Path(step) / "bank"
        d.mkdir()
        refs = {
            k: c.rows(d / (k + ".jsonl.gz"), v)
            for k, v in (("training", training), ("panel", panel))
        }
        assert all(
            list(c.consume(d / (k + ".jsonl.gz"), refs[k])) == v
            for k, v in (("training", training), ("panel", panel))
        )
        d.rename(BANK)
    counts = {
        k: dict(Counter(r["topic"] + "/" + r["lang"] for r in v))
        for k, v in (("training", training), ("panel", panel))
    }
    close(
        "sources",
        tick,
        bindings=pins,
        tokenizer=QWEN,
        files=refs,
        downloads=download.PINS,
        counts=counts,
        forms=forms,
        training=stamp(training),
        panel=panel,
    )


if __name__ == "__main__":
    enroll()
