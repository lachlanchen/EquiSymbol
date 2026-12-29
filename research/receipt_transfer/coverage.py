"""Census only the additional fit cohort's literal word addresses."""

from collections import Counter
import sys
import pyarrow.parquet as pq
from research.amount_reader.amounts import RUN
from . import study as s


def targets(doc, pin, *, image=False):
    assert doc["qualified"]
    keep = s.split_rows(pin, "learn")
    filters = {r["ordinal"]: r for r in keep}
    f = pq.ParquetFile(s.download.corpus("train"))
    columns = ["entities.total", "words", "bboxes", "image_size"]
    if image:
        columns.append("image")
    index = 0
    for batch in f.iter_batches(columns=columns, batch_size=8, use_threads=False):
        for j in range(len(batch)):
            if index in filters:
                yield filters.pop(index), batch.slice(j, 1).to_pylist()[0]
            index += 1
    assert not filters


def main(pin):
    t, b = s.begin(
        "coverage", s.R / "coverage.py", s.path("reserve"), s.cord.R / "amounts.py"
    )
    stats = Counter()
    cap = 0
    for meta, rec in targets(s.read("reserve", pin), pin):
        w, h = meta["width"], meta["height"]
        assert [rec["image_size"][k] for k in ("width", "height")] == [w, h]
        stats["pages"] += 1
        total = rec["entities"]["total"] or ""
        words = rec["words"]
        boxes = rec["bboxes"]
        assert len(words) == len(boxes)
        same = sum(x == total for x in words)
        if total and RUN.fullmatch(total):
            stats["numeric"] += 1
            stats["regime" + str(min(2, same))] += 1
            stats["whole_token"] += bool(same)
            stats["match_any_segment"] += any(total in RUN.findall(x) for x in words)
        stats["max_word_count"] = max(stats["max_word_count"], len(words))
        for text, (x, y, r, bottom) in zip(words, boxes, strict=True):
            stats["all"] += 1
            stats["out"] += not (0 <= x < r <= w and 0 <= y < bottom <= h)
            stats["right"] += r > 1000
            stats["bottom"] += bottom > 1000
            if RUN.fullmatch(text):
                stats["numbers"] += 1
                stats["length_gt15"] += len(text) > 15
                stats["decimal"] += "." in text
                stats["comma"] += "," in text
                cap = max(cap, len(text))
    s.finish("coverage", t, b, reserve=pin, stats=dict(stats), longest=cap)
    print(dict(stats), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
