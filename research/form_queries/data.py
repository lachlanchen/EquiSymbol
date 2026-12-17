"""Prepare the page and query stream separately from answer coordinates."""

from __future__ import annotations
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata
from zipfile import ZipFile, ZipInfo

import numpy as np

from equisymbol import form_ink as ink
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import write
from .fetch import RAW, LANGUAGES, PRIVATE, HERE, sha, load, hashes

FUN = Path(".local/stream-v1/forms/dataset.zip")
ORIGINAL = "c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f"
PLAN = "4da96ad8ab64e936ed94122df004ea63a4f6d1d698df2e5b0ec5e84f473f6c99"
SCRIPTS = (
    "research/form_queries/data.py",
    "research/form_queries/fetch.py",
    "equisymbol/form_ink.py",
    "radial/stream_folio.py",
)
ALL = (*LANGUAGES, "en")
DEST = PRIVATE / "corpus"
MATERIALS = HERE / "materials.json"
RECORDS = ("train.gz", "inputs.gz", "labels.gz", "names.zip")
TRAIN, INPUTS, LABELS, NAMES = (DEST / n for n in RECORDS)


def digest(blob):
    return sha256(blob).hexdigest()


def code():
    assert __debug__ and sha(HERE / "population.md") == PLAN
    return dict(
        population=PLAN,
        source={f: sha(f) for f in SCRIPTS},
        fonts={k: sha(ink.font_path(k)) for k in ink.TYPE},
    )


def normalize(value):
    return "".join(unicodedata.normalize("NFKC", value).split()).casefold()


def trim(raw, w, h):
    x, y, a, b = map(int, raw)
    assert list(raw) == [x, y, a, b]
    x, y, a, b = max(0, x), max(0, y), min(a, w), min(b, h)
    return [x, y, a, b] if x < a and y < b else None


def index(nodes, w, h):
    """Build the undirected incidence graph once, including one-sided links."""
    edges = set()
    labels = {}
    keys = Counter()
    for node in nodes:
        i = node["id"]
        assert i not in labels
        role = node["label"]
        labels[i] = dict(id=i, box=trim(node["box"], w, h), role=role)
        if role == "question":
            labels[i]["name"] = node["text"]
            keys[normalize(node["text"])] += 1
        for pair in node["linking"]:
            a, b = pair
            edges.add((min(a, b), max(a, b)))
    items = []
    status = Counter()
    for i, u in labels.items():
        if u["role"] != "question":
            continue
        name = u["name"]
        n = normalize(name)
        if not n or keys[n] != 1:
            status["blank" if not n else "repeated"] += 1
            continue
        linked = {a if i == b else b for a, b in edges if i == a or i == b}
        targets = [labels[j] for j in linked if j in labels and labels[j]["role"] == "answer"]
        if len(targets) != 1:
            status["multiple" if targets else "unlinked"] += 1
            continue
        v = targets[0]
        if not u["box"] or not v["box"]:
            status["box"] += 1
            continue
        status["used"] += 1
        items.append(
            dict(
                order=digest(name.encode("utf8")),
                name=name,
                key=i,
                value=v["id"],
                label=u["box"],
                box=v["box"],
            )
        )
    assert sum(status.values()) == sum(keys.values())
    return sorted(items, key=lambda x: x["order"]), status, list(labels.values())


def pages(key, part):
    if key == "en":
        assert part == "val" and sha(FUN) == ORIGINAL
        with ZipFile(FUN) as z:
            prefix = "dataset/testing_data/"
            names = sorted(
                s for s in z.namelist() if s.startswith(prefix + "images/") and s.endswith(".png")
            )
            assert len(names) == 50
            for name in names:
                entities = json.loads(z.read(prefix + "annotations/" + Path(name).stem + ".json"))[
                    "form"
                ]
                yield name, z.read(name), entities, None
        return
    root = RAW / (key + "." + part)
    records = load(str(root) + ".json")
    assert records["lang"] == key and len(records["documents"]) == (149 if part == "train" else 50)
    with ZipFile(str(root) + ".zip") as z:
        names = set(z.namelist())
        for d in records["documents"]:
            x = d["img"]
            name = x["fname"]
            assert name in names
            names.remove(name)
            yield name, z.read(name), d["document"], (x["width"], x["height"])
        assert not [k for k in names if k.lower().endswith((".jpg", ".png", ".jpeg"))]


def compare(items, training):
    forms = training["layouts"]
    info = Counter()
    for x in items:
        if "request" in x:
            x["seen"] = x.pop("request") in training["questions"]
        else:
            similarity = float(np.max(forms @ x.pop("layout")))
            x["cosine"] = similarity
            x["copy"] = x["source"] in training["compressed"] or x["pixels"] in training["decoded"]
            x["different"] = not x["copy"] and similarity < 0.98
            info["copy"] += int(x["copy"])
            info["different"] += int(x["different"])
    return info


def insert(z, d, blob):
    if d not in z.NameToInfo:
        z.writestr(ZipInfo(d), blob)


def source_locator(row):
    return FUN if row["lang"] == "en" else RAW / (row["lang"] + "." + row["split"] + ".zip")


def check(pin, private=()):
    if not __debug__ or sha(MATERIALS) != pin:
        raise ValueError("Expected the original corpus digest")
    x = load(MATERIALS)
    assert x["bindings"] == code()
    for path in private:
        assert path in (TRAIN, INPUTS, LABELS, NAMES) and sha(path) == x["prepared"][path.name]
    return x


def open_rows(pin, path):
    book = check(pin, [path])
    return list(load_rows(path, book["prepared"][path.name]))


def build(folder):
    fit = []
    screens = []
    targets = []
    report = {}
    train = dict(layouts=[], compressed=set(), decoded=set(), questions=set())

    @lru_cache(maxsize=32768)
    def printed(text, face):
        return ink.print_name(text, face)

    with ZipFile(folder / NAMES.name, "x") as z:
        for part, languages in (("train", LANGUAGES), ("val", ALL)):
            is_fit = part == "train"
            counts = {}
            for lang in languages:
                stats = Counter()
                for num, (member, raw, nodes, shape) in enumerate(pages(lang, part)):
                    image = ink.picture(raw)
                    width, height = image.size
                    if shape and shape != image.size:
                        raise ValueError(f"Source dimensions differ for {lang}, {num}")
                    items, status, entities = index(nodes, width, height)
                    base = dict(
                        id=f"{lang}.{part}.{num:03d}",
                        lang=lang,
                        split=part,
                        name=member,
                        source=digest(raw),
                        pixels=digest(image.tobytes()),
                        width=width,
                        height=height,
                    )
                    small = ink.layout(image)
                    stats["pages"] += 1
                    stats["with_questions"] += bool(items)
                    stats.update(status)
                    if is_fit:
                        train["layouts"].append(small)
                        train["compressed"].add(base["source"])
                        train["decoded"].add(base["pixels"])
                        train["questions"].update(
                            normalize(x["name"]) for x in entities if x["role"] == "question"
                        )
                        fit.append(dict(**base, entities=entities, pairs=items))
                        continue
                    screen = base | dict(layout=small)
                    stats.update(compare([screen], train))
                    truth = []
                    issued = []
                    for j, x in enumerate(items):
                        target = x | dict(request=normalize(x["name"]))
                        compare([target], train)
                        stats["novel"] += int(not target["seen"])
                        a, b, c, d = x["label"]
                        p, t, u, v = x["box"]
                        target["right"] = p >= c and min(d, v) > max(b, t)
                        stats["complex"] += int(not target["right"])
                        pics = {}
                        for face in ink.TYPE:
                            payload = printed(x["name"], face)
                            key = digest(payload)
                            insert(z, key, payload)
                            pics[face] = key
                        issued.append(dict(ordinal=j, pictures=pics))
                        truth.append(target)
                    for face in ink.TYPE:
                        fs = [r["pictures"][face] for r in issued]
                        stats["collision_" + face] += len(fs) - len(set(fs))
                        for j, y in enumerate(issued):
                            partner = next(
                                (
                                    (j + i) % len(fs)
                                    for i in range(1, len(fs))
                                    if fs[(j + i) % len(fs)] != fs[j]
                                ),
                                None,
                            )
                            y["partner_" + face] = partner
                            accepted = (
                                partner is not None
                                and ink.iou(items[j]["box"], items[partner]["box"]) < 0.1
                            )
                            truth[j]["exchange_" + face] = accepted
                            stats["exchange_" + face] += int(accepted)
                    # Every distinct exchange is run. Only the scorer knows which boxes overlap.
                    targets.append(
                        dict(
                            id=base["id"],
                            references=truth,
                            **{k: screen[k] for k in ("different", "copy", "cosine")},
                        )
                    )
                    screens.append(dict(**base, queries=issued))
                counts[lang] = dict(stats)
                print(part, lang, stats["pages"], stats["used"], flush=True)
            report[part] = counts
            if is_fit:
                train["layouts"] = np.stack(train["layouts"])
    assert len(fit) == 7 * 149 and len(targets) == len(screens) == 400
    for path, rows in zip(RECORDS, (fit, screens, targets), strict=False):
        h = save_rows(folder / path, rows)
        assert list(load_rows(folder / path, h)) == rows
    with ZipFile(folder / NAMES.name) as z:
        keys = {pic for x in screens for v in x["queries"] for pic in v["pictures"].values()}
        assert len(z.namelist()) == len(keys) and all(digest(z.read(k)) == k for k in keys)
    return report


def main():
    from research.glyph_law.inputs import bounds, receipt
    import cv2

    cv2.setNumThreads(1)
    t = perf_counter()
    c = bounds(6, False)
    assert not DEST.exists() and not MATERIALS.exists()
    b = code()
    files = {k: hashes(k) for k in ("train", "val")}
    files["english"] = sha(FUN)
    assert files["english"] == ORIGINAL
    with TemporaryDirectory(dir=PRIVATE) as d:
        folder = Path(d) / "material"
        folder.mkdir()
        counts = build(folder)
        pins = {p: sha(folder / p) for p in RECORDS}
        assert b == code()
        price = receipt(c, t)
        assert price["seconds"] < 1300 and price["swap_bytes"] == 0
        folder.rename(DEST)
        write(MATERIALS, dict(bindings=b, files=files, prepared=pins, counts=counts, cost=price))
        print("sealed", sha(MATERIALS), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
