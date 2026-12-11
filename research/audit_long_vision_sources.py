"""Check the prepared data, development exclusions and physical source files without fitting."""
import json
import sqlite3
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from research.long_vision_data import DB, RUN, WORK, checksum, key, raw_root, json_out


def main():
    manifest = json.loads((RUN/"data.json").read_bytes())
    dev = json.loads((RUN/"development.json").read_bytes())
    seal = json.loads((RUN/"review/reservation.json").read_bytes())
    review = json.loads((RUN/"review/rows.json").read_bytes())
    assert checksum(DB)==manifest["database"] and checksum(RUN/"development.json")==manifest["development"]
    assert checksum(RUN/"review/rows.json")==seal["rows"]
    exclusions = set()
    for split in ("test","validation"):
        path=raw_root()/"opus100-en-zh"/(split+".parquet")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
            for r in batch.to_pylist():
                exclusions.update(key(s.strip()) for s in r["translation"].values())
    conn=sqlite3.connect(f"file:{DB}?mode=ro",uri=True)
    assert conn.execute("pragma quick_check").fetchone()==("ok",)
    counts=Counter()
    pictures=set()
    books=set()
    seen_train_heads=set()
    held_cmrc={r["group"] for r in dev+review if r["task"]=="cmrc"}
    all_previous=set()
    for split in ("test","validation"):
        for s in (WORK/(split+".jsonl")).read_text().splitlines():
            all_previous.add(json.loads(s)["group"])
    chart_paths=set()
    for domain,payload in conn.execute("select domain,payload from samples"):
        counts[domain]+=1
        r=json.loads(payload)
        if domain=="translation":
            assert key(r["en"]) not in exclusions and key(r["zh"]) not in exclusions
        elif domain=="formation":
            seen_train_heads.add(r["head"])
            pictures.add(Path(r["path"]))
        elif domain in ("charts","science"):
            assert r["group"] not in all_previous
            p=WORK/"images"/r["image"]
            chart_paths.add(p)
            pictures.add(p)
        elif domain=="cmrc":
            assert key(r["passage"]) not in held_cmrc
        elif domain=="dialogue":
            assert key(r["prompt"]) not in all_previous
        elif domain=="books":
            books.add(r["book"])
    assert dict(counts)==manifest["counts"]
    assert not seen_train_heads.intersection(r["group"] for r in dev if r["task"]=="formation")
    assert not seen_train_heads.intersection(r["head"] for r in review if "head" in r)
    for path in pictures:
        assert checksum(path)==path.stem, path
    for r in review:
        if "path" in r:
            assert checksum(Path(r["path"]))==r["image_sha"] and Path(r["path"]) not in pictures
    from hashlib import sha256
    hashes=sorted(checksum(p) for p in pictures)
    result=dict(database=manifest["database"], development=manifest["development"], final_reservation=seal["rows"],
                counts=counts, pool_rows=sum(counts.values()), book_ids=len(books), formation_training_heads=len(seen_train_heads),
                encoded_training_images=len(pictures), distinct_image_hashes=len(set(hashes)),
                image_inventory=sha256("\n".join(hashes).encode()).hexdigest(),
                excluded_official_translation_side_hashes=len(exclusions), development_tasks=dict(Counter(r["task"] for r in dev)))
    json_out(Path("evidence/multimodal/long-vision/sources.json"),result)
    print(json.dumps(result))


if __name__=="__main__":
    main()
