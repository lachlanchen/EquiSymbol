"""Read five source fields from the sealed release. No answers, clues or boxes."""

from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
from equisymbol.document_eye import pages
from . import study as s
from .study import c, source


def group(r):
    return r["dataset_name"], r["type"]


def collect():
    by = {(k, "cognition VQA " + language): [] for k, language, n in s.KINDS}
    order = 0
    ids = set()
    for part, (f, n, h) in enumerate(source.members()):
        source.check(f, n, h)
        table = pq.ParquetFile(f)
        fields = ["id", "type", "dataset_name", "question", "image"]
        offset = 0
        for batch in table.iter_batches(
            batch_size=16, columns=fields, use_threads=False
        ):
            for r in batch.to_pylist():
                code = r["id"]
                assert code not in ids
                ids.add(code)
                if group(r) in by:
                    raw = r["image"]["bytes"]
                    key = s.raw(s.W / "pool" / c.digest(raw), raw)
                    by[group(r)].append(
                        dict(
                            id=code,
                            q=r["question"],
                            part=part,
                            offset=offset,
                            row=order,
                            source=key,
                            rank=s.rank(code, key),
                        )
                    )
                order += 1
                offset += 1
    assert order == 10000
    return by


def main():
    stage = "reserve"
    t, b = s.begin(stage, s.M / "pages.py", Path("ilm_client.py"))
    if (s.W / "pool").exists():
        raise FileExistsError("Reserve scratch already exists")
    by = collect()
    planes = set()
    queries = []
    cases = []
    counts = {}
    for name, language, wanted in s.KINDS:
        rows = by[name, "cognition VQA " + language]
        seen = Counter()
        take = []
        for item in sorted(rows, key=lambda x: (x["rank"], x["row"])):
            q = item.pop("q")
            temp = s.W / "pool" / item["source"]
            raw = c.check(temp, item["source"]).read_bytes()
            if not q or not q.strip() or "\0" in q or len(q) > 8192:
                seen["question"] += 1
                continue
            try:
                im = pages.photo(raw)
            except (OSError, ValueError, Image.DecompressionBombError):
                seen["decode"] += 1
                continue
            p = pages.identity(im)
            if p in planes:
                seen["duplicate"] += 1
                continue
            if len(take) >= wanted:
                seen["overflow"] += 1
                continue
            planes.add(p)
            (s.W / "png-jpg").mkdir(exist_ok=True)
            target = s.W / "png-jpg" / item["source"]
            if target.exists():
                c.check(target, item["source"])
            else:
                target.hardlink_to(temp)
            take.append(
                dict(
                    item,
                    index=len(queries),
                    dataset=name,
                    language=language,
                    picture=p,
                    width=im.width,
                    height=im.height,
                    question=c.digest(q),
                )
            )
            queries.append(dict(id=item["id"], question=q))
        for i, a in enumerate(take):
            a["donor"] = take[(i + 1) % len(take)]["index"]
        assert len(take) + sum(seen.values()) == len(rows)
        counts[name] = dict(
            available=len(rows), requested=wanted, selected=len(take), other=dict(seen)
        )
        cases.extend(take)
    h = c.rows(s.W / s.QUESTIONS, queries)
    saved = dict(cases=cases, sealed=h, edition=source.REVISION, counts=counts)
    assert s.inputs(saved) == (cases, [a["question"] for a in queries])
    s.finish(stage, t, b, **saved, draws=len(list(s.plan(cases))), parts=source.PARTS)
    print(counts)
    for key in {x["source"] for v in by.values() for x in v}:
        c.check(s.W / "pool" / key, key).unlink()
    (s.W / "pool").rmdir()


if __name__ == "__main__":
    main()
