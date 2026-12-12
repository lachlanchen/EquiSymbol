"""Cross-check NCCU masks, splits and a fixed visual inventory with alternate image decoding."""

from collections import defaultdict
import sys
import time
import sqlite3
from hashlib import sha256
import cv2
import numpy as np
from PIL import Image
from research.stream_cursive_sources import (
    OUTPUT,
    LOCAL,
    FOLDS,
    git,
    REV,
    enroll,
    BOOK,
    read,
    MANIFEST,
    load_rows,
    sha,
    write,
)
from radial.stream_atlas import normalize


def check(pin):
    start = time.monotonic()
    cv2.setNumThreads(1)
    parts, x = enroll(pin)
    rows = list(load_rows(BOOK, read(MANIFEST)["ledger"]))
    db = sqlite3.connect(":memory:")
    db.execute(
        "create table scans(id integer,fold text,label text,folder text,mask text,k int,blank int)"
    )
    db.executemany(
        "insert into scans values(?,?,?,?,?,?,?)",
        (
            (
                r["index"],
                r["split"],
                r["label"],
                r["variant"],
                r["mask"],
                int.from_bytes(sha256(b"equisymbol-hands-1/" + r["label"].encode()).digest(), "big")
                % 10,
                r["blank"],
            )
            for r in rows
        ),
    )
    expected = [
        (k[0])
        for k in db.execute("""select min(id) from scans group by mask having count(distinct label)=1
     and count(distinct fold)=1 and sum(blank)=0 and ((min(k)<8 and min(fold)='Training')
     or (min(k)=8 and min(fold)='Validation') or (min(k)=9 and min(fold)='Test')) order by 1""")
    ]
    kept = sorted(r["index"] for items in parts.values() for r in items)
    if kept != expected:
        raise ValueError("SQL exclusion mismatch")
    selection = []
    by_class = {}
    for s in FOLDS:
        sample = defaultdict(list)
        for r in parts[s]:
            sample[r["label"]].append(r)
        by_class[s] = set(sample)
        selection.extend(
            v for items in [a for a in sample.values() if len(a) > 1][:4] for v in items[:2]
        )
    if sum(map(len, by_class.values())) != len(set.union(*by_class.values())):
        raise ValueError("shared characters")
    grid = Image.new("L", (8 * 96, 6 * 96), 230)
    for i, r in enumerate(selection):
        raw = git(
            "show",
            REV
            + ":Cursive_Chinese_Calligraphy_Dataset/"
            + r["split"]
            + "/"
            + r["variant"]
            + "/"
            + r["filename"],
        )
        g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        z = x[r["index"]]
        if sha256(raw).hexdigest() != r["sha"] or not np.array_equal(normalize(g), z):
            raise ValueError("raw image drift")
        grid.paste(Image.fromarray(g), (i % 8 * 96, i // 8 * 192))
        grid.paste(Image.fromarray(255 - z).resize((96, 96)), (i % 8 * 96, i // 8 * 192 + 96))
    grid.save(LOCAL / "inspection.png")
    file = OUTPUT / "nccu_check.json"
    write(
        file,
        dict(
            source=pin,
            verifier=sha(__file__),
            accepted=len(kept),
            selected=[r["index"] for r in selection],
            sha_png=sha(LOCAL / "inspection.png"),
            seconds=time.monotonic() - start,
        ),
    )
    print("verified", sha(file), len(kept), len(selection))


if __name__ == "__main__":
    check(*sys.argv[1:])
