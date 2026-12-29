"""Select companies and pictures by address only."""

from collections import Counter
from math import ceil
import unicodedata

import pyarrow.parquet as pq
from . import study as s
from .study import c, download


def groups(company):
    source = unicodedata.normalize("NFKC", company or "").casefold()
    return "".join(x for x in source if x.isalnum())


def rank(name):
    return c.digest("receipt-transfer/v1/" + name)


def choose(rows, first):
    n = Counter(x["vendor"] for x in rows)
    batch = []
    count = 0
    for k in sorted(set(n) - {first}):
        if count >= ceil(len(rows) / 5):
            break
        batch.append(k)
        count += n[k]
    assert count >= ceil(len(rows) / 5)
    held = set(batch)
    for x in rows:
        x["subset"] = "report" if x["vendor"] in held else "learn"
    return dict(
        learn=dict(planes=len(rows) - count, vendors=len(n) - len(batch)),
        report=dict(planes=count, vendors=len(batch)),
    )


def roster(split):
    cols = ["image"] if split == "test" else ["image", "entities.company"]
    f = pq.ParquetFile(download.corpus(split))
    g = 0
    for data in f.iter_batches(batch_size=4, columns=cols, use_threads=False):
        for r in data.to_pylist():
            raw = r["image"]["bytes"]
            im = s.photo(raw)
            doc = dict(
                ordinal=g,
                picture=s.rgb(im),
                source=c.digest(raw),
                width=im.width,
                height=im.height,
            )
            if split == "train":
                assert set(r["entities"]) == {"company"}
                doc.update(vendor=rank(groups(r["entities"]["company"])))
            else:
                assert set(r) == {"image"}
            yield doc
            g += 1
    assert g == f.metadata.num_rows


def main():
    t, b = s.begin("reserve", s.R / "reserve.py", s.cord.ROSTER)
    same = {r["rgb"] for split in ("train", *s.cord.FOLDS) for r in s.cord_rows(split)}
    known = [r["picture"] for r in roster("test")]
    protected = set(known)
    selected = []
    names = {}
    train = list(roster("train"))
    first = train[0]["vendor"]
    removed = Counter()
    for x in train:
        p = x["picture"]
        if p in protected:
            removed["official"] += 1
        elif p in same:
            removed["cord"] += 1
        elif p in names:
            removed["duplicate"] += 1
        else:
            names[p] = x["vendor"]
            selected.append(x)
    counts = choose(selected, first)
    for k in ("learn", "report"):
        assert sum(r["subset"] == k for r in selected) == counts[k]["planes"]
    assert len(names) == len(selected) == len(train) - sum(removed.values())
    assert not set(names) & (protected | same)
    assert not {x["vendor"] for x in selected if x["subset"] == "learn"} & {
        x["vendor"] for x in selected if x["subset"] == "report"
    }
    qualified = (
        counts["learn"]["planes"] >= 300
        and counts["report"]["planes"] >= 80
        and counts["report"]["vendors"] >= 32
    )
    print(counts, dict(removed), qualified)
    h = c.rows(s.W / s.META, selected)
    s.finish(
        "reserve",
        t,
        b,
        inputs=download.PINS,
        counts=counts,
        removed=dict(removed),
        official_train=len(train),
        official_only_images=len(known),
        protected=len(protected),
        cord=len(same),
        qualified=qualified,
        sources=h,
        reported_vendor_hashes=[
            x["vendor"] for x in selected if x["subset"] == "report"
        ],
    )


if __name__ == "__main__":
    main()
