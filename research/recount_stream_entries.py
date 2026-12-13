"""Reconstruct the new internal roster from the prior inventory using SQL ranks."""

from pathlib import Path
from hashlib import sha256
from collections import Counter
import sys
import time
import sqlite3
import json
import fitz
import numpy as np
from PIL import Image
from research.stream_legend import sha, read, write
from research.stream_entry_inventory import PUBLIC, PRIVATE, BOOKS, source, editorial
from research.reserve_stream_entries import SUBSET, RESERVE, PLAN
from research.emit_stream_inline import cpu, receipt


def main(pin):
    tic = time.perf_counter()
    cg = cpu()
    out = PUBLIC / "addresses.json"
    assert sha(RESERVE) == pin and not out.exists()
    data = read(RESERVE)
    original = PUBLIC / "inventory.json"
    assert data["eligible"] and data["inventory"] == sha(original) and data["policy"] == sha(PLAN)
    info = read(original)
    assert sha(PRIVATE / "fit.json") == info["ledgers"]["fit"]
    pages = read(PRIVATE / "fit.json")
    db = sqlite3.connect(":memory:")
    db.executescript("""
    create table pages(i integer primary key,b text,n integer,key text);
    create table entries(p integer, position integer,id integer,word text);
    """)
    base = {}
    for i, p in enumerate(pages):
        n, b = p["page"], p["book"]
        assert n % 17 >= 2
        h = sha256(b"visual-entry-20261213/" + b.encode() + b"/" + str(n).encode()).hexdigest()
        db.execute("insert into pages values(?,?,?,?)", (i, b, n, h))
        base[b, n] = p
        for k, r in enumerate(p["rows"]):
            db.execute("insert into entries values(?,?,?,?)", (i, k, r["index"], r["word"]))
    db.executescript("""
        create view split as
        with ranks as (select *,row_number() over(partition by b order by key) j,
                  (count(*) over(partition by b))*15/100 lim from pages)
        select *,case when j<=lim then 3 when j<=lim*2 then 2 else 1 end as g from ranks;
        create view retained as
        with r as (select *,row_number() over(partition by word order by g,p,position) ordinal
                   from split s join entries e on s.i=e.p),
         y as (select *,count(*) over(partition by p) size from r where ordinal=1 or g=1)
        select g,b,n,p,position,id,word from y where size>=2;
        """)
    totals = Counter()
    for j, key in enumerate(("fit", "dev", "test"), 1):
        ledger = SUBSET / (key + ".json")
        assert data["ledgers"][key] == sha(ledger)
        actual = read(ledger)
        seq = [(p["book"], p["page"], r["index"], r["word"]) for p in actual for r in p["rows"]]
        target = db.execute(
            "select b,n,id,word from retained where g=? order by p,position", (j,)
        ).fetchall()
        assert target == seq
        for i, (b, n, idx, w) in enumerate(target):
            if j == 1:
                continue
            choices = [
                (abs(len(w) - len(t)), (h - i) % len(target), dict(page=m, index=k, word=t))
                for h, (v, m, k, t) in enumerate(target)
                if b == v and n != m and t not in base[b, n]["heads"]
            ]
            r = [
                r
                for p in actual
                if p["book"] == b and p["page"] == n
                for r in p["rows"]
                if r["index"] == idx
            ]
            assert len(r) == 1 and min(choices)[2] == r[0]["missing"]
            totals["distractors"] += 1
        for b in BOOKS:
            assert (
                sha(source(b)) == info["inputs"][b]
                and sha(editorial(b)) == info["inputs"][b + "-editorial"]
            )
            with editorial(b).open() as stream:
                raw = list(map(json.loads, stream))
            with fitz.open(source(b)) as pdf:
                for p in (x for x in actual if x["book"] == b):
                    n = p["page"]
                    page = pdf[n - 1]
                    factor = 1600 / page.rect.width
                    pix = page.get_pixmap(matrix=fitz.Matrix(factor, factor), colorspace=fitz.csGRAY)
                    a = np.frombuffer(pix.samples, dtype="u1").reshape(pix.height, pix.width)
                    assert (
                        sha256(f"{a.shape[1]},{a.shape[0]}:".encode() + a.tobytes()).hexdigest()
                        == p["pixels"]
                    )
                    cache = PRIVATE / "fit" / f"{b}-{n}.npy"
                    assert sha(cache) == p["cache_sha256"]
                    assert np.array_equal(
                        np.asarray(Image.fromarray(a).resize((640, 1024), Image.Resampling.LANCZOS)),
                        np.load(cache, allow_pickle=False),
                    )
                    for r in p["rows"]:
                        line = raw[r["index"]]
                        assert line["source_page"] == n and line["headword"] == r["word"]
                        for xy, name, check in zip(
                            line["cell_bboxes"], ["left", "right"], ["heading", "answer"], strict=True
                        ):
                            assert xy == r[name]
                            x, y, right, bottom = (
                                np.array(xy) * np.array([pix.width, pix.height] * 2)
                            ).astype(int)
                            data_c = a[y:bottom, x:right]
                            assert (
                                sha256(f"{right-x},{bottom-y}:".encode() + data_c.tobytes()).hexdigest()
                                == r[check]
                            )
                            totals["crops"] += 1
                        totals[key + "_requests"] += 1
                    totals[key + "_pages"] += 1
            print(key, b, flush=True)
    db.close()
    write(out, dict(verified=pin, tallies=totals, code=sha(Path(__file__)), cost=receipt(cg, tic)))
    print(dict(totals))


if __name__ == "__main__":
    main(sys.argv[1])
