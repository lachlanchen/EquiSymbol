"""Check every printed coordinate and every relation feature against its original source."""

from __future__ import annotations
from collections import Counter
import hashlib
import time
import sys
import numpy as np
from numba import njit
import torch
from safetensors.torch import load_file
from radial.stream_quotation import LineReader, PAGE, QUESTION, overlap, layout
from radial.stream_actions import Spellings
from radial.stream_raster import Tiles
from research.stream_quotation_data import (
    SEED,
    STEPS,
    INIT,
    MATRIX,
    CHARSET,
    SET,
    SEAL,
    PUB,
    configs,
    sources,
)
from research.stream_shelf import reader, LABELS
from research.stream_entry_pairs import digest
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

AUTH = "a637e0304decc97d2b12b306f28d52ed5b7d960a04295f59676910c8746daa33"
PROOF = PUB / "integrity.json"


def ready(pin):
    if not __debug__ or pin != AUTH or sha(SET) != AUTH:
        raise ValueError("Wrong table")
    r = read(SET)
    if r["pins"] != configs():
        raise ValueError("Bound code or source changed")
    for f, p in r["bindings"].items():
        if sha(MATRIX / f) != p:
            raise ValueError("Altered file " + f)
    return r


@njit
def inspect(cells, coords, profile):
    off = 0
    for t in range(len(coords)):
        p, m, q, n, x, y, u = coords[t]
        a = cells[p : p + m]
        b = cells[q : q + n]
        if off != u or len(a) != m or len(b) != n:
            return False
        j = 0
        while j < len(a):
            k = j
            while k < len(a) and a[k] != 0:
                k += 1
            for i in range(j, k):
                if profile[u + i, 0] != i - j + 1 or profile[u + i, 1] != k - i:
                    return False
            if k < len(a):
                if profile[u + k, 0] != 0 or profile[u + k, 1] != 0:
                    return False
            j = k + 1
        # Every maximal matching diagonal contributes individual witnesses.
        longest = np.zeros((m, 2), np.int32)
        for i in range(m):
            for j in range(n):
                if a[i] != b[j] or (i > 0 and j > 0 and a[i - 1] == b[j - 1]):
                    continue
                k = 1
                while i + k < m and j + k < n and a[i + k] == b[j + k]:
                    k += 1
                for v in range(k):
                    longest[i + v, 0] = max(k - v, longest[i + v, 0])
                    longest[i + v, 1] = max(v + 1, longest[i + v, 1])
        for i in range(m):
            for h in (0, 1):
                if min(32, longest[i, h]) != profile[u + i, h + 2]:
                    return False
        if not (0 <= x <= y < m and profile[u + x, 1] > y - x):
            return False
        off += m
    return off == len(profile)


def check_table(record):
    s = Spellings(Tiles.load())
    with np.load(CHARSET) as data:
        alpha = data["cells"]
        views = data["visual"]
    assert len(alpha) == len(set(alpha)) == record["size"] and alpha[0] == 10
    h = hashlib.sha256()
    catalogue = []
    for c, plane in zip(alpha, views, strict=True):
        letter = chr(c)
        g = s.cell(letter)
        assert g.width == g.height == 32 and s.bytes(s.render(letter.encode())) == letter.encode()
        h.update(bytes.fromhex(g.digest))
        catalogue.append(bytes.fromhex(g.digest))
        if c == 10:
            assert g.digest == record["line"]
        r = np.frombuffer(g.rgba, np.uint8).reshape(32, 32, 4)
        assert np.all(r[:, :, 3] == 255)
        b = 255 - r[:, :, 0]
        p = b[::2, ::2].astype(np.int32) + b[1::2, ::2] + b[::2, 1::2] + b[1::2, 1::2]
        assert np.array_equal((p.astype(np.float32) / 1020).ravel(), plane)
    assert h.hexdigest() == record["all"]
    return alpha, np.array(catalogue, dtype="V32")


def listed(hashes, part, p, shelf, alphabet, banned, blocked, eval_hashes):
    with np.load(MATRIX / (part + ".npz")) as z:
        rows = z["rows"]
        symbols = z["cells"]
    plane = np.load(MATRIX / (part + ".npy"), mmap_mode="r")
    assert int(symbols.max()) < len(alphabet)
    assert len(rows) == p["rows"] and inspect(symbols, rows, plane)
    for j in range(0, len(rows), 997):
        a, n, b, m, x, y, u = rows[j]
        page = symbols[a : a + n]
        ask = symbols[b : b + m]
        assert np.array_equal(plane[u : u + n, :2], layout(page, 0))
        assert np.array_equal(plane[u : u + n, 2:], overlap(page, ask))
    print("shape", part, len(plane), flush=True)
    h = hashlib.sha256()
    groups = set()
    categories = Counter()
    overlap_doc = 0
    active = -1
    unique = 0
    overlap_cells = 0

    def get(i, n):
        return alphabet[symbols[i : i + n]].astype("<i4", copy=False).tobytes().decode("utf-32le")

    for a, n, b, m, x, y, u in rows:
        assert 0 < n <= PAGE and 0 < m <= QUESTION
        if active != a:
            unique += 1
            active = a
            page = get(a, n)
            title = page.split("\n", 1)[0]
            doc = shelf.lookup(title)
            assert doc and doc.text() == page and doc.head == title
            group = doc.group
            groups.add(group)
            assert group not in blocked
            assert part == (
                "dev"
                if int(
                    hashlib.sha256(("illustrated-calibration-v1/" + group).encode()).hexdigest()[:8], 16
                )
                % 20
                == 0
                else "fit"
            )
            overlap_doc += (
                hashlib.sha256(b"folio/1" + hashes[symbols[a : a + n]].tobytes()).hexdigest()
                in eval_hashes
            )
            lineno = 1
            location = len(title) + 1
            fields = {}
            seen = set()
            for s in doc.sections:
                label = LABELS[s["source"]]
                location += len(f"[{lineno}] {s['title']}\n")
                lineno += 1
                for k, v in s["facts"].items():
                    index0 = location + len(k) + 1
                    if (label, k) not in seen and k not in s["abridged"] and v.strip():
                        fields[index0] = (k, s["source"], v)
                    location = index0 + len(v) + 1
                    seen.add((label, k))
            assert location == n + 1
        q = get(b, m)
        assert digest(q) not in banned
        k, src, v = fields[x]
        categories[src] += 1
        assert page[x : y + 1] == v and title in q and k in q and LABELS[src] in q and "\n" not in v
        overlap_cells += int(v in q)
        h.update(bytes.fromhex(digest([group, q, digest(page), int(x), int(y) + 1])))
    assert h.hexdigest() == p["in_order"] and len(groups) == p["groups"] and categories == p["sources"]
    lengths = []
    for e in range(STEPS if part == "fit" else 1):
        with np.load(MATRIX / (part + str(e) + ".npz")) as z:
            order = z["order"]
            tasks = z["tasks"]
        assert np.array_equal(np.sort(order), np.arange(len(rows)))
        index = 0
        for lo, c, N, M in tasks:
            assert lo == index and c * N <= 32768 and 1 <= c <= 128
            chosen = rows[order[lo : lo + c]]
            assert chosen[:, 1].max() <= N <= PAGE and chosen[:, 3].max() <= M <= QUESTION
            index += c
        assert index == len(rows)
        lengths.append(len(tasks))
    assert lengths == p["steps"]
    return groups, dict(
        unique=unique,
        matched_letters=len(plane),
        answer_seen_in_prompt=overlap_cells,
        visual_pages_in_evaluation=overlap_doc,
        items=len(rows),
        groups=len(groups),
        batches=lengths,
    )


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    assert not PROOF.exists()
    t = ready(pin)
    torch.manual_seed(SEED)
    v = LineReader()
    assert sum(p.numel() for p in v.parameters()) == t["params"]
    init = load_file(str(INIT))
    assert (
        all(torch.equal(p, init[k]) for k, p in v.state_dict().items())
        and v.state_dict().keys() == init.keys()
    )
    alphabet, glyphs = check_table(t["palette"])
    items = read(SEAL)["cases"]
    banned = {q["question"] for c in items for q in c["questions"]}
    excluded = {c["family"] for c in items}
    old, prev = sources()
    metrics = {}

    def fingerprint(doc):
        # The panel was sealed as a Folio hash; corresponding comparisons are carried out through the rendered cells.
        return doc["original"]

    hashes = {fingerprint(c) for c in items}
    with reader(pictures=False) as shelf:
        for part, p in t["panels"].items():
            groups, stats = listed(
                glyphs, part, p, shelf, alphabet, banned | prev, excluded | old, hashes
            )
            assert not stats["visual_pages_in_evaluation"]
            excluded |= groups
            metrics[part] = stats
    assert ready(pin) == t
    write(
        PROOF,
        dict(
            data=pin,
            code=sha(__file__),
            splits=metrics,
            params=t["params"],
            entries=t["palette"]["size"],
            peak=receipt(cg, start),
        ),
    )
    print("verified", sha(PROOF), metrics, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
