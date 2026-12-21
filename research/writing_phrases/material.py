"""All training masks and both optical alphabets. No held answer import."""

from __future__ import annotations
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import subprocess
import cv2
import numpy as np
import orjson

from research.idiom_paths import material as held
from research.idiom_paths.source import MASK
from . import source, study as s
from .study import c
from equisymbol.visual_dialogue import gap_decision as g

N, G = 577157, 84709


def answers():
    keys = {}
    with (s.W / source.FILES[1]).open(encoding="utf-8", newline="") as fp:
        for k, v in csv.reader(fp):
            assert k not in keys and MASK.fullmatch(k) and v in set("0123456789")
            keys[k] = int(v)
    assert len(keys) == N
    return keys


def encode(reader):
    keys = answers()
    x = np.empty((2, N, 64), np.int16)
    y = np.empty(N, "U4")
    ranges = []
    q = 0
    with (s.W / source.FILES[0]).open("rb") as f:
        for j, line in enumerate(f):
            row = orjson.loads(line)
            options = row["candidates"]
            assert len(options) == 10 and all(
                isinstance(z, str) and len(z) == 4 for z in options
            )
            base = q
            for paragraph in row["content"]:
                for k, window in held.blanks(paragraph):
                    y[q] = options[keys.pop(k)]
                    for face in range(2):
                        x[face, q] = [reader.code(ch, face) for ch in window]
                    q += 1
            ranges.append(q - base)
            assert 1 <= ranges[-1] <= 10
            if (j + 1) % 8192 == 0:
                print("groups", j + 1, flush=True)
    assert not keys and q == N and len(ranges) == G and not x[:, :, 30:34].any()
    bad = (x < 0).sum((1, 2)).tolist()
    return x.clip(min=0).astype("<u2"), y, np.asarray(ranges), bad


def screened(rows, program, mask, forms, folder):
    # An occurrence must fit in a single window. Ignore unknowns and padding.
    # Supply TRAIN as the search bank. The program returns one hit per bank item.
    x = np.asarray(rows, dtype="<u2")
    if x.shape != (len(x), 64) or np.any(x > s.V):
        raise ValueError("Training shape")
    files = []
    exact = set()
    for k, (a, b) in enumerate(zip(mask, forms, strict=True)):
        if a.shape != (len(a), 64) or b.shape != (len(a), 10, 4):
            raise ValueError("Held shape")
        padded = np.repeat(a[:, None, :], 10, 1).astype("<u2")
        padded[:, :, 30:34] = b
        path = Path(folder) / f"gallery-{k}.u16"
        padded.tofile(path)
        files.append(path)
        exact.update(t.tobytes() for t in a.astype("<u2"))
    original = x.copy()
    original[:, 30:34] = 0
    identical = np.fromiter(
        (t.tobytes() in exact for t in original), dtype=bool, count=len(x)
    )
    result = subprocess.run(
        [program, str(len(x)), *files],
        input=x.tobytes(),
        capture_output=True,
        check=True,
    )
    found = np.frombuffer(result.stdout, dtype=np.uint8).reshape(len(files), len(x))
    assert found.max() < 2
    return identical, found.astype(bool)


def filter_by_group(sizes, rows):
    assert sum(sizes) == len(rows) and min(sizes) > 0
    rejected = np.logical_or.reduceat(rows, np.cumsum(sizes) - sizes)
    return rejected, np.repeat(rejected, sizes)


def candidates(bank, face):
    a = []
    b = []
    for split in s.SPLITS:
        d = held.dataset(bank, split)
        a.append(d["x"][face])
        b.append(np.repeat(d["y"][face], d["sizes"], axis=0))
    return a, b


def filter_data(train, y, sizes, reader, prior, folder):
    terms, locator = np.unique(y, return_inverse=True)
    locator = locator.reshape(-1)
    codes = np.asarray(
        [[[reader.code(ch, t) for ch in word] for word in terms] for t in range(2)],
        np.int16,
    )
    omitted = (codes < 0).any((0, 2))[locator]
    keep = np.ones(len(y), bool)
    compiler = held.compiler(folder)
    stats = {}
    flags = []
    for f in range(2):
        full = train[f].copy()
        full[:, 30:34] = codes[f, locator].clip(min=0)
        x, p = candidates(prior, f)
        same, hits = screened(full, compiler, x, p, folder)
        repeat = same | hits.any(0)
        flags.append(np.stack([same, *hits], axis=1))
        keep[repeat | omitted] = False
        stats[s.FACES[f]] = dict(
            identical=int(same.sum()),
            run=hits.sum(1).tolist(),
            combined=int(repeat.sum()),
            visible=int((codes[f, locator] > 0).all(1).sum()),
        )
        print("screen", f, int(repeat.sum()), flush=True)
    reject, removed = filter_by_group(sizes, ~keep)
    assert (~removed).any()
    return (
        ~removed,
        np.stack(flags),
        stats
        | dict(
            missing_target=int(omitted.sum()),
            dropped_direct=int((~keep).sum()),
            dropped_groups=int(reject.sum()),
            dropped_rows=int(removed.sum()),
            retained=int((~removed).sum()),
        ),
    )


def build_dictionary(names, reader):
    """Identify each letter by complete ink. Extend the alphabet for the word channel."""
    proof = []
    descriptor = []
    alphabet = []
    for face in (0, 1):
        base = reader.palette
        known = {g.stamp(ch, face).digest: i for i, ch in enumerate(base.chars) if i}
        assert len(known) == s.V - 1
        symbols = list(base.chars)
        thumbnails = [base.images[face]]
        added = []
        rows = []
        aliases = 0
        for word in names:
            figures = []
            for ch in str(word):
                tile = g.stamp(ch, face)
                digest = tile.digest
                if digest not in known:
                    known[digest] = len(symbols)
                    symbols.append(ch)
                    added.append(g.forms(tile))
                i = known[digest]
                assert i > 0 and tile == g.stamp(symbols[i], face)
                if i < s.V:
                    assert reader.code(ch, face) == i
                figures.append(i)
                aliases += int(symbols[i] != ch)
            rows.append(figures)
        if added:
            thumbnails.append(np.stack(added, axis=0))
        z = np.asarray(rows, dtype="<i4")
        keys = {}
        group = []
        for i, word in enumerate(rows):
            group.append(keys.setdefault(tuple(word), i))
        proof.append(
            dict(
                font=s.FACES[face],
                extra=len(added),
                letter_aliases=aliases,
                phrases=len(keys),
                row_aliases=len(names) - len(keys),
                in_alphabet=int((z < s.V).all(1).sum()),
            )
        )
        descriptor.append(
            dict(
                alphabet=np.asarray(symbols, dtype="U1"),
                pictures=np.concatenate(thumbnails),
                phrases=z,
                first=np.asarray(group, "<i4"),
            )
        )
        alphabet.append(len(symbols))
    assert max(alphabet) < 65536
    return descriptor, proof


def private_book(x):
    words = np.asarray(x["names"])
    assert words.ndim == 1 and words.tolist() == sorted(set(words.tolist()))
    for j in range(2):
        d = {k: x[f"{k}{j}"] for k in ("first", "alphabet", "pictures", "phrases")}
        n = len(d["alphabet"])
        assert n <= 65535 and n >= s.V and d["pictures"].shape == (n, 20, 20)
        assert d["pictures"].dtype == np.uint8 and not d["pictures"][0].any()
        assert d["phrases"].shape == (len(words), 4)
        assert d["phrases"].min() > 0 and d["phrases"].max() < n
        assert d["first"].shape == (len(words),)
        first = {}
        for i, value in enumerate(d["phrases"].tolist()):
            assert d["first"][i] == first.setdefault(tuple(value), i)
    return x


def main(pin, method, proof):
    now = s.begin("material")
    cv2.setNumThreads(1)
    if (method, proof) != (s.METHOD, s.PROOF) or s.FOLDER.exists():
        raise ValueError("Check method and release")
    info, b = s.old.read("material", pin)
    assert info["stage"] == "material"
    meta = source.edition()
    original = {f: source.validate(s.W / f, meta) for f in source.FILES}
    b |= s.bind(s.D / "material.py", s.old.R / "matches.cpp")
    reader = held.Reader(g.Palette.open(s.old.WEIGHTS / "atlas.npz"))
    x, y, sizes, bad = encode(reader)
    with TemporaryDirectory(dir=s.W) as temp:
        keep, flags, screen = filter_data(x, y, sizes, reader, info, temp)
        names, labels, counts = np.unique(
            y[keep], return_inverse=True, return_counts=True
        )
        labels = labels.reshape(-1)
        assert len(names) > 1 and np.all(names[labels] == y[keep])
        old = np.repeat(np.arange(G, dtype="<i4"), sizes)
        assert len(np.unique(old[keep])) == G - screen["dropped_groups"]
        z, identity = build_dictionary(names, reader)
        book = {
            "names": names,
            **{k + str(j): v for j, f in enumerate(z) for k, v in f.items()},
        }
        private_book(book)
        kept = x[:, keep].copy()
        fields = {}
        for f, tag in enumerate(s.FACES):
            ar = kept[f]
            n = len(set(row.tobytes() for row in ar))
            fields[tag] = dict(
                distinct_windows=n,
                duplicates=len(ar) - n,
                seen=int(((ar > 0) & (ar < s.V)).sum()),
                padding=int((ar == s.V).sum()),
                unresolved=int((ar == 0).sum() - 4 * len(ar)),
                unprinted_all=int(bad[f]),
            )
        folder = Path(temp) / "material"
        folder.mkdir()
        np.savez(
            folder / "course.npz", x=kept, y=labels.astype("<i4"), groups=old[keep]
        )
        np.savez(folder / "book.npz", **book)
        np.savez(folder / "screen.npz", flags=flags, kept=keep, sizes=sizes)
        files = {file.name: c.sha(file) for file in folder.iterdir()}
        with np.load(folder / "course.npz", allow_pickle=False) as t:
            assert np.array_equal(t["x"], kept) and (names[t["y"]] == y[keep]).all()
        with np.load(folder / "book.npz", allow_pickle=False) as t:
            for k in book:
                assert np.array_equal(t[k], book[k])
        folder.rename(s.FOLDER)
    s.finish(
        "material",
        now,
        b,
        original=original,
        held=pin,
        files=files,
        questions=N,
        groups=G,
        screen=screen,
        letters=identity,
        fields=fields,
        phrases=len(names),
        singletons=int((counts == 1).sum()),
        maximum=int(counts.max()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
