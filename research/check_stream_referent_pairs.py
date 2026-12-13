"""Reopen every original pixel, question and reference endpoint before optimization."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from struct import pack
import sys
import time
import numpy as np
from PIL import Image

from radial.stream_raster import Tiles
from research import stream_referent_pairs as original
from research.check_stream_spot_data import count_spans
from research.stream_referent_books import (
    DEST,
    PUB,
    read,
    write,
    h,
    sha,
    cpu,
    receipt,
    reader,
    excluded,
    entries,
    OUTPUT,
)

DATA = original.DATA
AUDIT = PUB / "admission.json"
CODE = "research/check_stream_spot_data.py"


def drawings(keys):
    raster = Tiles.load()
    matrix = np.load(DATA / "plane.npy", mmap_mode="r")
    forbidden = original.reserved()
    used = {"fit": set(), "dev": set()}
    codes = Counter()
    combined = set()
    image_only = set()
    whole = sha256()
    width = 0
    with reader() as book:
        for key, row in zip(keys, matrix, strict=True):
            if isinstance(key, str):
                im = Image.fromarray(raster.tile(key))
            else:
                im = Image.open(BytesIO(book.picture(key)))
            assert im.width == im.height and im.width in (32, 64)
            digest = sha256(pack("<II", *im.size) + im.convert("RGBA").tobytes()).digest()
            if isinstance(key, dict):
                assert digest.hex() == key["digest"] and key["digest"] not in forbidden
                used[key["split"]].add(key["digest"])
                width += im.width
            v = im.convert("RGB").resize((32, 32), Image.Resampling.LANCZOS).convert("L")
            p = 1.0 - np.array(v, dtype="i4").reshape(16, 2, 16, 2).sum((1, 3)) / 1020.0
            # Four complete Walsh rows, one per group of six bits, most significant first.
            y = int.from_bytes(digest[:3], "big")
            signs = [
                (-1) ** ((a & b).bit_count()) / 8
                for a in ((y >> shift) & 63 for shift in (18, 12, 6, 0))
                for b in range(64)
            ]
            assert np.array_equal(row[:256], p.flatten().astype("f4"))
            assert np.array_equal(row[256:], signs)
            whole.update(digest)
            codes[y] += 1
            image_only.add(sha256(row[:256]).digest())
            combined.add(sha256(row).digest())
    assert not used["fit"] & used["dev"] and len(combined) == len(keys)
    return dict(
        cells=len(keys),
        images={k: len(v) for k, v in used.items()},
        source_width=width,
        distinct_fp=len(codes),
        distinct_crop=len(image_only),
        distinct_joint=len(combined),
        collisions_by_multiplicity={str(k): v for k, v in Counter(codes.values()).items()},
        pixels=whole.hexdigest(),
    )


def check_text_rows(side, letters, titles, reserved):
    with np.load(DEST / f"{side}.npz") as raw:
        cells, row, good = raw["cells"], raw["row"], raw["valid"]
    seq = sha256()
    unique = set()
    offset = m = 0
    for start in range(0, len(row), 4096):
        for loc, n, q, k, ct in row[start : start + 4096].tolist():
            assert loc == offset and m == k and 0 < q <= n <= 256 and ct > 0
            phrase = "".join(letters[i] for i in cells[loc : loc + n].tolist())
            assert h(phrase[:q]) not in reserved
            targets = good[k : k + ct].tolist()
            a, b = targets[0]
            key = phrase[a : b + 1]
            assert key in titles and 1 <= len(key) <= 96
            assert targets == count_spans(phrase[:q], phrase[q:], key)
            unique.add(key)
            seq.update(key.encode("utf-8") + b"\0")
            m += ct
            offset += n
    assert len(cells) == offset and len(good) == m
    return dict(rows=len(row), titles=len(unique), sha=seq.hexdigest(), spans=m, cells=offset), row[
        :, 1
    ].copy()


def interventions(side, vocab, keys, eligible, withheld):
    with np.load(DATA / f"{side}.npz") as raw:
        seq, prior, alternate, pairs, choices, rows = map(
            lambda n: raw[n], ("cells", "valid", "other", "pairs", "choices", "row")
        )
    assert len(seq) == rows[:, 1].sum() and np.array_equal(rows[:, 1], rows[:, 2])
    assert np.array_equal(rows[:, 0], np.cumsum(rows[:, 1]) - rows[:, 1])
    assert (
        (rows[:, 4] == 1).all()
        and np.array_equal(rows[:, 3], np.arange(len(rows)))
        and (rows[:, 1] <= 256).all()
    )
    assert (
        (choices >= 0).all()
        and (choices[:, :2] < 2).all()
        and (choices[:, 2:] >= 2).all()
        and (choices[:, 2:] < 4).all()
    )
    assert len(prior) == len(rows) == len(alternate) == pairs.shape[0] * 4 == choices.size
    if side == "dev":
        assert np.all(choices == np.arange(4))
    assert np.all(prior == alternate[np.arange(len(rows)) ^ 1])
    repeated = 0
    incident = set()
    for k, (a, b, t, z) in enumerate(pairs.tolist()):
        assert a in eligible[side, original.BANKS[t]] and b in eligible[side, original.BANKS[t]]
        assert vocab[a][1] != vocab[b][1] and vocab[a][0] != vocab[b][0] and z in (0, 1)
        ends = []
        frames = []
        for j in range(4):
            idx = 4 * k + j
            p, n = rows[idx, :2]
            msg = [keys[i] for i in seq[p : p + n].tolist()]
            text = "".join(w if isinstance(w, str) else "\ufffc" for w in msg)
            assert h(text) not in withheld
            target, partner = prior[idx].tolist(), alternate[idx].tolist()
            i0, i1 = sorted((target, partner))
            assert 0 <= i0[0] <= i0[1] < i1[0] <= i1[1] < n
            assert (target == i0) == (j % 2 == 0)
            fixed = vocab[(a, b)[(j // 2) ^ (j % 2)]]
            term = msg[target[0] : target[1] + 1]
            if t == 2:
                assert text.count("\ufffc") == 2 and len(term) == 1 and term[0]["split"] == side
                assert any(w["c"] == fixed[0] and w["sha"] == term[0]["sha"] for w in fixed[2])
                incident.add(term[0]["digest"])
            else:
                assert "".join(term) == fixed[0]
                repeated += int(text.count(fixed[0]) > 1)
            frames.append((msg[: i0[0]], msg[i0[1] + 1 : i1[0]], msg[i1[1] + 1 :]))
            ends.append(term)
        assert ends[0] == ends[3] != ends[1] == ends[2]
        assert frames[0] == frames[2] and frames[1] == frames[3]
        assert frames[0][:2] == frames[1][:2] and frames[0][2] != frames[1][2]
    return dict(
        blocks=len(pairs),
        rows=len(rows),
        pictures=len(incident),
        repeated_words=repeated,
        duplicate_role_pairs=int(np.sum(choices[:, [0, 2]] == choices[:, [1, 3]])),
    ), rows[:, 1].copy()


def batches(side, base, pair, summary):
    n = len(base)
    count = len(pair) + n
    full = np.concatenate((base, np.repeat(pair.reshape(-1, 4).max(1), 4)))
    for e, previous in enumerate(summary):
        with np.load(DATA / f"{side}{e}.npz") as rec:
            order, shapes = rec["order"], rec["shape"]
        assert len(order) == count and np.all(np.bincount(order, minlength=count) == 1)
        assert np.array_equal(shapes[:, 1], np.cumsum(shapes[:, 2]) - shapes[:, 2])
        assert shapes[:, 2].sum() == count and shapes[:, 2].max() <= 256 and shapes[:, 2].min() > 0
        assert (shapes[:, 0] * shapes[:, 2]).max() <= 16384
        assert np.all((full[order] + 7) // 8 * 8 == np.repeat(shapes[:, 0], shapes[:, 2]))
        assert np.all((order >= n) == np.repeat(shapes[:, 3], shapes[:, 2]))
        assert np.all(shapes[shapes[:, 3] == 1, 2] % 4 == 0)
        block = (order[order >= n] - n).reshape(-1, 4)
        assert np.all((block[:, 0] % 4) == 0) and np.all(block - block[:, :1] == np.arange(4))
        stat = dict(
            rows=count,
            steps=len(shapes),
            role_steps=int(shapes[:, 3].sum()),
            padded=int(np.dot(shapes[:, 0].astype("i8"), shapes[:, 2])),
        )
        assert stat == previous


def main(pin):
    start = time.perf_counter()
    limits = cpu()
    meta = original.check(pin)
    assert not AUDIT.exists()
    keys = read(DATA / "map.json")
    pixels = drawings(keys)
    assert pixels["distinct_fp"] == meta["plane"]["distinct_codes"]
    print("features", pixels, flush=True)
    blocked = excluded()
    vocab, which = entries(blocked)
    assert h("\n".join(repr(x[:2]) for x in vocab)) == meta["vocabulary"]
    eligible = {k: set(x) for k, x in which.items()}
    groups = {s: {vocab[i][1] for i in eligible[s, "all"]} for s in original.TRAIN}
    assert not groups["fit"] & groups["dev"] and not (groups["fit"] | groups["dev"]) & blocked[0]
    text = {}
    paired = {}
    for side in original.TRAIN:
        titles = {vocab[i][0] for i in eligible[side, "all"]}
        sizes = []
        for k in [side, "supplement"] if side == "fit" else [side]:
            text[k], length = check_text_rows(k, keys, titles, blocked[1])
            old = meta["extra"] if k == "supplement" else read(OUTPUT)["parts"][side]
            assert text[k]["rows"] == old["requests"]
            print(k, text[k], flush=True)
            sizes.append(length)
        paired[side], lengths = interventions(side, vocab, keys, eligible, blocked[1])
        assert all(
            v == meta["blocks"][side][k] for k, v in paired[side].items() if k != "repeated_words"
        )
        batches(side, np.concatenate(sizes), lengths, meta["schedule"][side])
        print(side, paired[side], flush=True)
    assert meta == original.check(pin)
    write(
        AUDIT,
        dict(
            implementation=sha(__file__),
            helpers=sha(CODE),
            interventions=pin,
            alphabet=pixels,
            ordinary=text,
            contrasted=paired,
            counts={s: len(groups[s]) for s in groups},
            cost=receipt(limits, start),
        ),
    )
    print(sha(AUDIT))


if __name__ == "__main__":
    main(*sys.argv[1:])
