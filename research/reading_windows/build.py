"""Build and compress an optical training course. Only sources enter the overlap screen."""

import hashlib
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from equisymbol import window_reader as net
from equisymbol.phrase_runs import Lexicon
from radial.ilm.paper import BookInput
from radial.stream_attention_transfer import positions
from research.reading_transfer.overlap import Runs
from research.visual_evidence import project
from research.visual_language import cache

from . import reserve
from . import study as s
from .reserve import norm, q
from .study import c, key

RULE = "4a7b2c186398fe67ca1db7864bddb31929363b116d262a01dfc6f96c439e7742"
BAG = "lessons"
ARMS = ("train", "calibrate")
PRESENT = ("sources.gz", "train.gz", "calibration.gz")
OLD = ("SQuAD", "DuReader")
NOW = ("QuAC", "CJRC")


def doc(source, origin):
    return dict(
        id=source["id"],
        language=source["language"],
        sites=source["sites"],
        absent=source["absent"],
        question=source["question"],
        passage=source["passage"],
        collection=origin[s.LANG.index(source["language"])],
    )


def prior(rows):
    p = {norm(r["passage"]) for r in rows}
    q = {norm(r["question"]) for r in rows}
    check = Runs(p)

    def duplicate(x):
        a = norm(x)
        return a in p or check.hit(a)

    return duplicate, q


def filtered():
    pop = c.read(q.sources.OUT, q.base.POP)
    old = q.base.dataset(q.COURSE)
    ids = set(map(int, old["calibration"]))
    original = [doc(v, OLD) for v in project.rows("train", pop)]
    cal = [
        doc(v, OLD) for i, v in enumerate(project.rows("calibration", pop)) if i in ids
    ]
    assert len(original) == 83148 and len(cal) == 658
    # Protect earlier secondary evaluation and original calibration from new training.
    checked = list(
        c.consume(
            q.sources.PRIVATE / "dev.sources.gz", pop["private"]["dev.sources.gz"]
        )
    )
    checked.extend(
        c.consume(
            q.PRIVATE / "transfer.gz",
            c.read(q.OUT / "source.json")["files"]["transfer.gz"],
        )
    )
    checked.extend(cal)
    exclude, questions = prior(checked)
    held = Counter()
    added = []
    control = []
    for lang in s.LANG:
        for r in reserve.source(lang, True):
            p = r["passage"]
            k = key("calibration", lang, r["name"])
            part = control if int(k, 16) % 20 == 0 else added
            held[lang + "_input"] += len(r["qas"])
            if not norm(p) or len(p) > net.PAGE:
                held[lang + "_bounds"] += len(r["qas"])
                continue
            if exclude(p):
                held[lang + "_prior_passage"] += len(r["qas"])
                continue
            valid = list(reserve.qa(r, True))
            held[lang + "_annotation_or_question"] += len(r["qas"]) - len(valid)
            for item in valid:
                if norm(item["question"]) in questions:
                    held[lang + "_prior_question"] += 1
                    continue
                part.append(doc(dict(**item, passage=p), NOW))
    records = original + added
    exclude, questions = prior(records)
    for r in control:
        if exclude(r["passage"]) or norm(r["question"]) in questions:
            held[r["language"] + "_training_link"] += 1
        else:
            cal.append(r)
    return dict(train=records, calibrate=cal), dict(held)


def dependency():
    release = c.read(s.DEEP, s.READER)
    files = {
        key: c.check(s.DEEP.parent / r["path"], r["sha256"])
        for key, r in release["files"].items()
    }
    paths = [c.check(k, v["sha256"]) for k, v in release["alphabet"].items()]
    return files, paths


def table(chars, folder):
    # The training index and the lexical grouping key are both functions of pixels.
    bound = cache.audit(project.TABLE)
    ids, inventory = project.optical(chars, bound, folder)
    files, _ = dependency()
    lex = c.read(files["phrases"])
    vocab = Lexicon(lex["keys"], lex["scores"])
    lookup = {v: i + 1 for i, v in enumerate(lex["hashes"])}
    spelling = BookInput("trained").symbols.alphabet.spelling
    hashes = [hashlib.sha256(spelling.cell(x).rgba).hexdigest() for x in sorted(chars)]
    assert len(hashes) == len(set(hashes)) and len(hashes) < 32768
    address = np.asarray([0] + [lookup.get(h, 0) for h in hashes], "<u2")
    inventory["no_run"] = int((address[1:] == 0).sum())
    return ids, inventory, vocab, address


def geometry():
    # Index by n*(n-1)//2 + i. The question flag is recovered separately.
    matrix = []
    for n in range(1, net.LIMIT + 1):
        raw = np.ones(n + 1, "<u2")
        matrix.append(positions(raw, 1)[1:, 1:8])
    return np.concatenate(matrix)


def compress(lookup, ink, q):
    raw = positions(ink, q)
    bits = np.packbits(raw[:, 8:], axis=1, bitorder="little").view("<u2").reshape(-1)
    decoded = np.empty_like(raw)
    for i, j in ((0, q), (q, len(ink))):
        t = (j - i) * (j - i - 1) // 2
        decoded[i:j, 0] = 255 if i == 0 else 0
        decoded[i:j, 1:8] = lookup[t : t + (j - i)]
    decoded[:, 8:] = ((bits[:, None] >> np.arange(10)) & 1) * 255
    if not np.array_equal(decoded, raw):
        raise ValueError("Layout reconstruction failed")
    return bits


def windows(record):
    q, p = record["question"], record["passage"]
    covered = []
    labels = []
    views = net.windows(len(p), len(q))
    for w in views:
        # local address in the concatenation, not in the passage alone
        hits = [
            w.address(i, j) + len(q) * net.INTERVAL
            for i, j in record["sites"]
            if w.first <= i < w.stop
        ]
        labels.append(hits)
        covered.extend(hits)
    if len(covered) != len(record["sites"]) or bool(covered) == record["absent"]:
        raise ValueError("Ambiguous ownership")
    return views, labels


def encode(rows, folder, ids, lex, addr, lut):
    folder.mkdir()
    index = []
    meta = []
    answers = []
    sources = Counter()
    views_count = Counter()
    off = 0
    for i, r in enumerate(rows):
        views, labels = windows(r)
        lang = s.LANG.index(r["language"])
        meta.append(
            [len(index), len(views), lang, len(r["question"]), len(r["passage"])]
        )
        sources[(r["collection"] + "_") + ("absent" if r["absent"] else "present")] += 1
        views_count[len(views)] += 1
        for v, targets in zip(views, labels, strict=True):
            index.append([off, len(r["question"]), v.size, *v.bounds, i, 0])
            answers.append(targets)
            off += len(r["question"]) + v.size
    index = np.array(index, "<i4")
    meta = np.array(meta, "<i4")
    exact = np.full((len(index), max(1, max(map(len, answers)))), -1, "<i4")
    for i, a in enumerate(answers):
        exact[i, : len(a)] = a
    miss = 0
    with (folder / "marks").open("xb") as ink_file, (folder / "runs").open(
        "xb"
    ) as tokens:
        batch = 1024
        for lo in range(0, len(meta), batch):
            blocks = []
            repeats = []
            a = int(meta[lo, 0])
            b = int(meta[lo + batch, 0]) if lo + batch < len(meta) else len(index)
            for r in rows[lo : lo + batch]:
                question, paragraph = r["question"], r["passage"]
                for win in net.windows(len(paragraph), len(question)):
                    value = question + paragraph[win.origin : win.end]
                    keys = np.frombuffer(
                        value.translate(ids).encode("utf-16le", "surrogatepass"), "<u2"
                    )
                    assert (
                        len(keys) == len(value)
                        and keys.min() > 0
                        and keys.max() <= len(ids)
                    )
                    blocks.append(keys)
                    repeats.append(compress(lut, keys, len(question)))
            ink = np.concatenate(blocks)
            visual = addr[ink]
            miss += int((visual == 0).sum())
            groups = lex.group(visual, index[a:b, 1:3])
            assert groups.owners.max() < 32768 and groups.words.max() < 32768
            assert len(groups.owners) == len(ink) == index[a:b, 1:3].sum()
            index[a:b, 6] = groups.lengths
            np.stack((ink, groups.owners, np.concatenate(repeats)), axis=1).astype(
                "<i2"
            ).tofile(ink_file)
            groups.words.astype("<i2").tofile(tokens)
            if lo % (20 * batch) == 0:
                print(folder.name, lo, len(rows), a, b, flush=True)
    np.savez(folder / "index.npz", data=index, records=meta, targets=exact)
    assert int(index[-1, 0] + sum(index[-1, 1:3])) == off and off < 2**31
    assert (folder / "marks").stat().st_size == off * 6 and (
        folder / "runs"
    ).stat().st_size == len(index) * 966 * 2
    return dict(
        questions=len(rows),
        views=len(index),
        marks=off,
        meta=len(meta),
        unmapped=miss,
        inventory=dict(sources),
        view_counts={str(k): v for k, v in sorted(views_count.items())},
        sites=int((exact >= 0).sum()),
        max_alternatives=exact.shape[-1],
        addresses=int(index[:, 6].sum()),
    )


def main(reservation, method):
    assert method == RULE
    book = s.read("reserve", reservation)
    t, b = s.begin(
        "course",
        s.R / "build.py",
        s.R / "reserve.py",
        s.path("reserve"),
        c.check(s.A / "learning.md", RULE),
        "radial/stream_attention_transfer.py",
        "radial/stream_pointer_vision.py",
        "radial/ilm/paper.py",
        "equisymbol/phrase_runs.py",
        "equisymbol/window_reader.py",
        "equisymbol/phrase_runs.cpp",
        "research/visual_evidence/project.py",
        "research/visual_support/course.py",
        "research/visual_language/cache.py",
    )
    assert book["addresses"]
    files, alphabet = dependency()
    b.update(c.pins([*files.values(), *alphabet]))
    items, held = filtered()
    chars = set()
    digests = {}
    for arm, rows in items.items():
        u = hashlib.sha256()
        for r in rows:
            u.update(r["id"].encode())
            chars.update(r["question"])
            chars.update(r["passage"])
        digests[arm] = u.hexdigest()
    print(
        "planned", {k: len(v) for k, v in items.items()}, held, len(chars), flush=True
    )
    out = s.W / BAG
    assert not out.exists()
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp) / BAG
        root.mkdir()
        ids, inventory, lex, address = table(chars, root)
        lut = geometry()
        np.save(root / "geometry.npy", lut)
        counts = {k: encode(items[k], root / k, ids, lex, address, lut) for k in ARMS}
        print("compiled", counts, inventory, flush=True)
        os.rename(root, out)
    record = c.pins(sorted(p for p in out.rglob("*") if p.is_file()))
    s.finish(
        "course",
        t,
        b,
        reservation=reservation,
        files=record,
        unavailable=held,
        source_order=digests,
        inventory=inventory,
        counts=counts,
        bytes=sum(Path(k).stat().st_size for k in record),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
