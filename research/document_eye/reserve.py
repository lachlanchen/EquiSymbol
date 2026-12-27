"""Enroll pictures before using any answers or predictions.

Only image identity, question, document length and address enter development
admission. The gold and OCR rows remain in the unchanged upstream archive.
"""

from base64 import b64encode
from collections import Counter, defaultdict
import sys
import unicodedata
from zipfile import ZipFile, ZipInfo

import numpy as np

from research.reading_on import origin
from research.reading_on.study import u, b, w
from . import raw, fetch, study as z
from .study import c, parent as o


def normalize(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum()
    )


def glyphs(q):
    try:
        return origin.paint(q)
    except ValueError:
        return None


def metadata(i, d, row):
    q = row["question"]
    page = row["image_id"]
    owner = row["url"]
    assert isinstance(q, str) and isinstance(row["id"], str)
    assert isinstance(page, str) and (isinstance(owner, str) or owner is None)
    return dict(
        i=i,
        row=d,
        id=row["id"],
        qid=c.digest(row["id"]),
        image=page,
        question=q,
        url=c.digest(owner) if owner else None,
        document_length=len(row["document"]),
        rank=c.digest("document-eye-v1/" + row["id"]),
    )


def earlier(course, split_questions):
    """Record matched old questions without earlier answers."""
    candidates = set()
    pictures = set()
    totals = Counter()
    text = defaultdict(set)
    ink = defaultdict(set)
    for rec in split_questions:
        q = rec["question"]
        candidates.add(normalize(q))
        if len(q) <= 96 and (v := glyphs(q)):
            pictures.add(c.digest(v))

    def check(k, word, painted=False):
        standard = normalize(word)
        totals[k] += 1
        if standard in candidates:
            text[standard].add(k)
        if painted and len(word) <= 96 and (v := glyphs(word)):
            key = c.digest(v)
            if key in pictures:
                ink[key].add(k)

    with ZipFile(c.check(o.DU, course["archive"])) as book:
        for split in ("train", "dev"):
            for part in ("search", "zhidao"):
                name = f"raw/{split}set/{part}.{split}.json"
                with book.open(name) as f:
                    for v in f:
                        check("du2_" + split, c.orjson.loads(v)["question"])
    for source, key, reader in (("quotation", u.SPAN, w), ("choice", u.OPTION, b)):
        pack = reader.read("course", key)
        card = reader.read("roster", pack["roster"])
        for r in c.consume(reader.W / "train.gz", card["files"]["train.gz"]):
            check(source, r["q"] if source == "quotation" else r["fields"][1], True)

    cells, table, index = (
        np.load(o.file(course, n + ".npy"), allow_pickle=False)
        for n in ("values", "tiles", "rows")
    )
    for start, _, length, *_ in index:
        ids = cells[start : start + length]
        p = c.digest(table[ids.astype(int) - 1].tobytes())
        if p in pictures:
            ink[p].add("writer")
    totals["writer"] = len(index)
    return totals, text, ink


def eligibility(dev, train, old):
    totals, text, ink = old
    trained = {normalize(t["question"]) for t in train}
    train_ink = {
        c.digest(v)
        for t in train
        if len(t["question"]) <= 96 and (v := glyphs(t["question"]))
    }
    pages = {t["image"] for t in dev}
    urls = {t["url"] for t in dev if t["url"]}
    hits = Counter()
    for t in train:
        t["id_overlap"] = t["image"] in pages
        t["url_overlap"] = bool(t["url"] and t["url"] in urls)
    for d in dev:
        q = d["question"]
        key = normalize(q)
        failed = []
        if not key:
            failed.append("empty")
        if len(q) > 96:
            failed.append("width")
        if key in trained:
            failed.append("printed_train")
        failed.extend("named_" + k for k in sorted(text.get(key, ())))
        raw_q = glyphs(q) if len(q) <= 96 else None
        if not raw_q:
            if len(q) <= 96:
                failed.append("paint")
        else:
            d["ink"] = c.digest(raw_q)
            if d["ink"] in train_ink:
                failed.append("pictured_train")
            failed.extend("pixels_" + k for k in sorted(ink.get(d["ink"], ())))
        d["excluded"] = failed
        hits.update(failed)
    return hits


def assign(dev, images, limit=256, decode=raw.decode):
    keep = set()
    selected = []
    for d in sorted(dev, key=lambda item: (item["rank"], item["i"])):
        pid = d["image"]
        if d["excluded"]:
            continue
        if "sha" not in d or pid not in images:
            d["excluded"].append("missing")
            continue
        group = {("page", pid), ("sha", d["sha"]), ("q", normalize(d["question"]))}
        if d["url"]:
            group.add(("url", d["url"]))
        if group & keep:
            d["excluded"].append("duplicate")
            continue
        if not raw.viewable(d["size"]):
            d["excluded"].append("dimension")
            continue
        if len(selected) >= limit:
            d["excluded"].append("after_limit")
            continue
        try:
            sample = decode(images[pid], "L")
            assert list(sample.size) == list(d["size"])
        except (ValueError, OSError):
            d["excluded"].append("decode")
            continue
        del sample
        keep.update(group)
        selected.append(d)
    return selected


def summary(rows):
    a = np.array([r["document_length"] for r in rows])
    return dict(
        n=len(rows),
        screens=len(set(r["image"] for r in rows)),
        urls=len({r["url"] for r in rows if r["url"]}),
        tokens_top=int(a.max()) if a.size else 0,
        tokens=int(a.sum()),
        median=float(np.median(a)) if a.size else None,
        photos=len({r["sha"] for r in rows if "sha" in r}),
    )


def main(archive_pin, writer_pin):
    t, bound = z.begin(
        "reservation",
        z.R / "reserve.py",
        z.R / "raw.py",
        o.path("roster"),
        o.R / "origin.py",
        origin.FONT,
        u.R / "study.py",
        w.R / "study.py",
        b.R / "study.py",
        w.path("course"),
        b.path("course"),
    )
    file = z.source(archive_pin)
    acquisition = c.orjson.loads((z.W / "acquired.jsonl").read_bytes().splitlines()[-1])
    assert (
        acquisition["sha256"] == archive_pin
        and acquisition["published_md5"] == fetch.MD5
    )
    course = o.read("roster", writer_pin)
    train = [metadata(*r) for r in raw.rows(file, "train")]
    dev = [metadata(*r) for r in raw.rows(file, "dev")]
    print("training and development", len(train), len(dev), flush=True)
    past = earlier(course, dev)
    screen = eligibility(dev, train, past)
    print("screened", past[0], screen, flush=True)
    held = {}
    address = defaultdict(list)
    for split, rows in (("dev", dev), ("train", train)):
        for r in rows:
            address[split, r["image"]].append(r)
    used = {}
    seen = Counter()
    devhashes = set()
    for split, pid, data in raw.blocks(file):
        seen[split] += 1
        shape = raw.shape(data)
        sha = c.digest(data)
        key = (split, pid)
        if key in used:
            assert used[key] == sha
        used[key] = sha
        for r in address.get(key, ()):
            r.update(sha=sha, size=list(shape))
        if split == "dev":
            devhashes.add(sha)
            if any(not item["excluded"] for item in address.get(key, ())):
                held[pid] = data
        if seen[split] % 1000 == 0:
            print(split, seen[split], "verified", flush=True)
    # Exclude public URL overlaps in addition to the required hard duplicates.
    for t0 in train:
        t0["id_overlap"] |= ("dev", t0["image"]) in used
        t0["bytes_overlap"] = bool(t0.get("sha") in devhashes)
        t0["allowed"] = not (
            t0["bytes_overlap"] or t0["id_overlap"] or t0["url_overlap"]
        ) and raw.viewable(t0.get("size", (0, 0)))
    accepted = assign(dev, held)
    print("enrolled", len(accepted), flush=True)
    work = {k: 0 for k in ("train.gz", "dev.gz", "sample.gz", "sample.zip")}
    work["train.gz"] = c.rows(z.W / "train.gz", train)
    work["dev.gz"] = c.rows(z.W / "dev.gz", dev)
    payload = []
    for index, d in enumerate(accepted):
        picture = glyphs(d["question"])
        assert c.digest(picture) == d["ink"]
        payload.append(
            dict(
                index=index,
                q=b64encode(picture).decode("ascii"),
                **{k: d[k] for k in ("ink", "i", "sha", "size", "qid", "rank", "row")},
            )
        )
    work["sample.gz"] = c.rows(z.W / "sample.gz", payload)

    def bundle(f):
        with ZipFile(f, "w") as part:
            for d in accepted:
                pixels = held[d["image"]]
                assert c.digest(pixels) == d["sha"]
                part.writestr(ZipInfo(d["sha"]), pixels)

    work["sample.zip"] = c.install(z.W / "sample.zip", bundle)
    good = [r for r in train if r["allowed"]]
    reasons = Counter(r["excluded"][0] for r in dev if r["excluded"])
    record = [
        {k: v for k, v in row.items() if k not in ("q", "size", "row")}
        for row in payload
    ]
    assert len(accepted) + sum(reasons.values()) == len(dev)
    assert not ({x["sha"] for x in good} & devhashes)
    assert not (
        {x["image"] for x in good} & {img for (role, img) in used if role == "dev"}
    )
    z.publish(
        "reservation",
        t,
        bound,
        archive=archive_pin,
        acquisition=acquisition,
        writer=writer_pin,
        files=work,
        train=summary(train),
        dev=summary(dev),
        selected=summary(accepted),
        allowed=summary(good),
        collisions={
            k: sum(r[k] for r in train)
            for k in ("id_overlap", "url_overlap", "bytes_overlap")
        },
        earlier=past[0],
        screen=screen,
        first_reason=reasons,
        images=seen,
        qualified=len(accepted) >= 96,
        cases=record,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
