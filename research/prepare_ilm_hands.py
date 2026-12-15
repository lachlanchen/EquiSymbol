"""Original pen masks and a print-only reference bank. No STUST answer column here."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import numpy as np
from PIL import Image, ImageOps

from radial.ilm.impressions import normalize, AREA
from research import prepare_ilm_impressions as printset, stream_stust as handwriting
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows

PUB = printset.PUB / "handwriting"
HOME = printset.HOME / "handwriting"
PREP = PUB / "preparation.json"
BANK = HOME / "bank"
PLAN = PUB / "protocol.md"
INVENTORY = "3141ee498ab690eb3443daac4d39b2ae24cb3bf0652acce86bce0973b6e50c15"
CHECK = "5d7e5440169119950930adcea8e0333acfce316c8e181f4a54652bb370c0437c"
N = 20975
TOTAL = 55531
SIZE = 55514
QUERY = "observed.u8"
BOOK = "reference.u8"
LENS = "counts.u8"
NAMED = "positions.json"
BLANK = bytes(AREA)


def bind(plan, prep, verified):
    if (
        not __debug__
        or sha(PLAN) != plan
        or sha(printset.PREP) != prep
        or sha(printset.VERIFY) != verified
    ):
        raise ValueError("Print or protocol digest missing")
    p = read(printset.PREP)
    assert p["source"] == printset.binding() and p["census"]["kept"] == N
    assert read(printset.VERIFY)["preparation"] == prep
    assert sha(handwriting.STORE) == INVENTORY and sha(handwriting.PUB / "verify.json") == CHECK
    assert sha(handwriting.ARCHIVE) == handwriting.FILE
    reports = read(handwriting.STORE)
    assert reports["primary"]["total"] == SIZE and reports["all"]["total"] == TOTAL
    assert sha(handwriting.VIEW) == reports["source"]
    return dict(
        protocol=plan,
        print_source=prep,
        print_check=verified,
        inventory=INVENTORY,
        recount=CHECK,
        png=handwriting.FILE,
        images=reports["source"],
        code={
            p.name: sha(p)
            for p in (
                Path(__file__),
                Path(handwriting.__file__),
                Path("research/stream_stust_release.py"),
                Path("research/stream_exam_kit.py"),
                *printset.CODE,
            )
        },
    )


def position(c):
    return sha256(f"hand-gallery/{c}".encode("ascii")).digest()


def groups(base, extras, keys):
    """First retain every distinct source. A noncanonical image must have one owner."""
    buyer = {im: key for key, im in base.items()}
    if len(buyer) != len(keys) or None in buyer:
        raise ValueError("Reference is incomplete")
    for layer in extras:
        for k in keys:
            pic = layer.get(k)
            if pic is not None and buyer.setdefault(pic, k) != k:
                buyer[pic] = None
    for k in keys:
        row = [base[k]]
        for layer in extras:
            p = layer.get(k)
            if p is not None and buyer[p] == k and p not in row:
                row.append(p)
        yield row


def gallery(where):
    start = perf_counter()
    base, _, _ = printset.alphabet()
    keys = sorted(base, key=position)
    assert len(keys) == len(set(keys)) == N and all(len(base[c]) == AREA for c in keys)
    extras = []
    for name in printset.TRAIN[1:]:
        face = printset.Face(name)
        extras.append({k: face.view(k) for k in keys})
    sizes = []
    with (where / BOOK).open("xb") as f:
        for row in groups(base, extras, keys):
            assert 1 <= len(row) <= 10
            sizes.append(len(row))
            f.write(b"".join(row))
    write(where / NAMED, keys)
    (where / LENS).write_bytes(bytes(sizes))
    assert (where / BOOK).stat().st_size == AREA * sum(sizes)
    return dict(
        size=len(sizes),
        impressions=sum(sizes),
        distribution=Counter(sizes),
        counts_sha256=sha(where / LENS),
        order_sha256=sha(where / NAMED),
        seconds=perf_counter() - start,
    )


def read_png(packet, i, row):
    if row["i"] != i or sha256(packet).hexdigest() != row["raw"]:
        raise ValueError("Image changed")
    with Image.open(BytesIO(packet)) as frame:
        assert frame.mode == "L" and frame.size == (96, 96) and frame.format == "PNG"
        assert sha256(frame.tobytes()).hexdigest() == row["gray"]
        return normalize(ImageOps.invert(frame))


def observed(where):
    start = perf_counter()
    public = read(handwriting.STORE)
    view = handwriting.images(handwriting.source())
    entries = load_rows(handwriting.VIEW, public["source"])
    seen = Counter()
    n = 0
    with (where / QUERY).open("xb") as f:
        for i, (record, row) in enumerate(zip(view, entries, strict=True)):
            ink = read_png(record, i, row)
            f.write(ink if ink is not None else BLANK)
            seen[ink] += 1
            n += 1
    assert n == TOTAL and (where / QUERY).stat().st_size == AREA * n
    return dict(
        n=n,
        empty=seen.pop(None, 0),
        unique=len(seen),
        duplicate_rows=sum(j - 1 for j in seen.values()),
        seconds=perf_counter() - start,
    )


def authenticate(pin, need=(QUERY, LENS, BOOK)):
    if not __debug__ or sha(PREP) != pin:
        raise ValueError("Need the original source digest")
    s = read(PREP)
    b = s["bindings"]
    if b != bind(b["protocol"], b["print_source"], b["print_check"]):
        raise ValueError("Source mismatch")
    for name in need:
        if sha(BANK / name) != s["files"][name]:
            raise ValueError("Table changed")
    return s


def visual(pin):
    s = authenticate(pin)
    q = np.fromfile(BANK / QUERY, np.uint8).reshape(TOTAL, 32, 32)
    x = np.fromfile(BANK / BOOK, np.uint8).reshape(-1, 32, 32)
    lengths = np.fromfile(BANK / LENS, np.uint8)
    assert lengths.shape == (N,) and int(lengths.sum()) == len(x) == s["gallery"]["impressions"]
    assert 0 < lengths.min() <= lengths.max() <= 10 and (x.max((1, 2)) > 0).all()
    active = np.flatnonzero(q.max((1, 2)) > 0)
    assert len(active) == TOTAL - s["queries"]["empty"]
    return q[active], active, x, lengths


def main(plan, prep, verified):
    start = perf_counter()
    root = cpu()
    b = bind(plan, prep, verified)
    if PREP.exists() or BANK.exists():
        raise FileExistsError(BANK)
    HOME.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=HOME) as tmp:
        where = Path(tmp) / "bank"
        where.mkdir()
        keys = gallery(where)
        print(keys, flush=True)
        queries = observed(where)
        assert b == bind(plan, prep, verified)
        files = {name: sha(where / name) for name in (QUERY, BOOK, LENS, NAMED)}
        cost = receipt(root, start)
        assert cost["seconds"] < 2700 and not cost["swap_bytes"]
        where.rename(BANK)
        write(PREP, dict(bindings=b, files=files, gallery=keys, queries=queries, cost=cost))
        print(sha(PREP), queries, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
