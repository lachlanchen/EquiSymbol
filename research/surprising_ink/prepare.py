"""Prepare only pre-screened FIT articles. The publisher pairs enter a veto, never the learner."""

from collections import Counter
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata
from pathlib import Path
import numpy as np
import cv2

from equisymbol.visual_dialogue import ink, shape_names
from radial.stream_codec import StreamCodec, START, END
from research.visible_subject import study as prior
from research.stream_filter import aho

from . import study as s, enrol
from .study import c

VOC = Path("models/glyph-stream/bytes.json")
BANK = s.W / "training"
GROUPS = ("wikipedia-zh", "minimind")
CAP = 1 << 22
TOO_SMALL = 16
PAD = s.V
EMPTY = 0x110000
IDX = np.dtype([("start", "<u8"), ("key", "V16"), ("length", "<u4")])
CLEAN = re.compile(r"[\W_]+", re.UNICODE)


def clean(text):
    return CLEAN.sub("", unicodedata.normalize("NFKC", text).casefold())


class Veto:
    """All 24-runs. Every 24-run contains an aligned full 12-mer of the reference.

    The small automaton screens articles only. A hit triggers an exact check of
    the entire article to rule out dependence on the first reported match.
    """

    def __init__(self, stream):
        short = set()
        long = set()
        anchors = set()
        stats = Counter()
        for line in stream:
            phrase = clean(line)
            n = len(phrase)
            if n < 8:
                stats["under8"] += 1
            elif n < 24:
                short.add(phrase)
                stats["short"] += 1
            else:
                long.update(phrase[k : k + 24] for k in range(n - 23))
                anchors.update(phrase[k : k + 12] for k in range(0, n - 11, 12))
                stats["long"] += 1

        def make(seq):
            return (
                aho.BytesAhoCorasick(
                    [x.encode() for x in sorted(seq)],
                    implementation=aho.Implementation.ContiguousNFA,
                )
                if seq
                else None
            )

        self.short = make(short)
        self.long = long
        self.anchor = make(anchors)
        self.stats = dict(stats, exact=len(short), runs=len(long), anchors=len(anchors))

    def blocks(self, line):
        t = clean(line)
        if len(t) < 8:
            return False
        key = t.encode("utf-8")
        if self.short is not None and self.short.find_matches_as_indexes(key):
            return True
        if (
            len(t) < 24
            or self.anchor is None
            or not self.anchor.find_matches_as_indexes(key)
        ):
            return False
        return any(t[k : k + 24] in self.long for k in range(len(t) - 23))


def guard_lines(q):
    def values(home, f, name, meta):
        for row in c.consume(home / f, meta["files"][f]):
            yield row[name]

    yield from values(enrol.ROOT, "reading.jsonl.gz", "source", q)
    yield from values(enrol.ROOT, "writing.jsonl.gz", "target", q)
    yield from values(enrol.ROOT, "references.jsonl.gz", "wording", q)
    old = c.read(prior.path("sources"), s.PREVIOUS)
    yield from values(prior.FRAMES, "references.jsonl.gz", "wording", old)


def windows(text):
    """Pad only the last partial line. A window never crosses an article boundary."""
    a = np.frombuffer(text.encode("utf-32-le"), dtype="<u4")
    if len(a) < TOO_SMALL:
        return np.empty((0, s.MAXLEN), dtype="<u4")
    tail = len(a) % s.MAXLEN
    if tail:
        if tail < TOO_SMALL:
            a = a[:-tail]
        else:
            temp = np.full(len(a) + s.MAXLEN - tail, EMPTY, dtype="<u4")
            temp[: len(a)] = a
            a = temp
    a = a.reshape(-1, s.MAXLEN)
    han = ((a >= 0x4E00) & (a <= 0x9FFF)).sum(axis=1)
    return a[han * 3 >= (a != EMPTY).sum(axis=1)]


def originals(group, codec):
    note = c.BASE / "documents" / (group + ".json")
    meta = c.read(note)
    if meta["codec"] != codec.sha or meta["collection"] != group:
        raise ValueError("FIT source or codec mismatch")
    records = c.HOME / "documents" / group

    def data(f, dtype):
        p = c.check(records / f, meta["files"][f])
        return np.memmap(p, mode="r", dtype=dtype)

    rows = data("fit.idx", IDX)
    ids = data("fit.u16", "<u2")
    if len(rows) != meta["documents"]["fit"] or len(ids) != meta["tokens"]["fit"]:
        raise ValueError("Malformed training file")
    end = 0
    for item in rows:
        start = int(item["start"])
        n = int(item["length"])
        end0 = end
        end = start + n
        if start != end0 or ids[start] != START or ids[end - 1] != END:
            raise ValueError("Missing document boundaries")
        # UTF-8 glyphs span variable numbers of subword pieces.
        yield codec.engine.decode(ids[start + 1 : end - 1].tolist(), errors="strict")
    if end != len(ids):
        raise ValueError("Unindexed training data")


def collect(documents, block, folder, group, freq, cap=CAP):
    tally = Counter()
    with (folder / (group + ".raw")).open("xb") as f:
        for i, text in enumerate(documents):
            tally["checked"] += 1
            if block.blocks(text):
                tally["excluded"] += 1
                continue
            pieces = windows(text)[: cap - tally["windows"]]
            if not len(pieces):
                tally["unusable"] += 1
                continue
            f.write(pieces.tobytes())
            tally["used"] += 1
            tally["windows"] += len(pieces)
            if tally["windows"] >= cap:
                break
            if i % 50000 == 0:
                print(group, i, tally["windows"], flush=True)
    file = folder / (group + ".raw")
    if not file.stat().st_size:
        raise ValueError("No training windows")
    with file.open("rb") as fd:
        while raw := fd.read(4 << 22):
            arr = np.frombuffer(raw, dtype="<u4")
            freq += np.bincount(arr, minlength=EMPTY + 1)
            tally["characters"] += int((arr != EMPTY).sum())
    if tally["windows"] > cap or file.stat().st_size != tally["windows"] * s.MAXLEN * 4:
        raise ValueError("Window count mismatch")
    return dict(tally)


def form(ch, serif):
    if not ch.isprintable() or ch.isspace() or not ink.supported(ch, serif):
        return None
    try:
        picture = ink.letter(ch, serif).original()
    except (ValueError, OSError):
        return None
    field = shape_names.patch(picture, picture.width / 2, picture.height / 2)
    cell = cv2.resize(field, (20, 20), interpolation=cv2.INTER_AREA)
    return cell if int(cell.max()) >= 20 else None


def alphabet(freq, limit=s.V):
    order = np.argsort(-freq[:EMPTY], kind="stable")
    blank = np.zeros((20, 20), dtype=np.uint8)
    chars = [""]
    a = [blank]
    b = [blank]
    table = {blank.tobytes()}
    rejected = Counter()
    for i in order:
        if len(chars) >= limit or not freq[i]:
            break
        word = chr(i)
        x, y = form(word, False), form(word, True)
        if x is None or y is None:
            rejected["unavailable"] += 1
            continue
        found = {x.tobytes(), y.tobytes()}
        if not table.isdisjoint(found):
            rejected["ambiguous"] += 1
            continue
        table.update(found)
        chars.append(word)
        a.append(x)
        b.append(y)
    if len(chars) != limit:
        raise ValueError("Insufficient training alphabet")
    return chars, np.stack((a, b)), dict(rejected)


def compile_streams(folder, chars, stats):
    address = np.zeros(EMPTY + 1, dtype="<u2")
    address[[ord(ch) for ch in chars[1:]]] = np.arange(1, len(chars))
    address[EMPTY] = len(chars)
    n = len(chars)
    un = np.zeros(n, dtype=np.int64)
    bi = np.zeros((n, n), dtype=np.int32)
    files = {}
    for group, tally in stats.items():
        inp = folder / (group + ".raw")
        out = folder / (group + ".u16")
        known = total = 0
        with inp.open("rb") as f, out.open("xb") as g:
            while raw := f.read(4 << 22):
                a = address[np.frombuffer(raw, dtype="<u4")].reshape(-1, s.MAXLEN)
                total += len(a)
                g.write(a.tobytes())
                histogram = np.bincount(a.ravel(), minlength=n + 1)
                un += histogram[:n]
                known += int(histogram[1:n].sum())
                mask = a[:, 1:] < n
                left = a[:, :-1][mask]
                right = a[:, 1:][mask]
                # Accumulate repeated pairs exactly.
                np.add.at(bi, (left, right), 1)
        assert total == tally["windows"]
        tally["known"] = known
        files[out.name] = c.sha(out)
        inp.unlink()
    count = sum(g["characters"] for g in stats.values())
    assert un.sum() == count and bi.sum() == count - sum(
        g["windows"] for g in stats.values()
    )
    assert 0 <= bi.min() and int(un.max()) < 2**31
    np.savez_compressed(folder / "markov.npz", un=un, bi=bi)
    files["markov.npz"] = c.sha(folder / "markov.npz")
    return files, dict(
        unigrams=int(un.sum()),
        pairs=int(bi.sum()),
        distinct_pairs=int(np.count_nonzero(bi)),
    )


def main(pin):
    t = s.begin("train-data")
    cv2.setNumThreads(1)
    q, tree = s.load("enrol", pin)
    if BANK.exists():
        raise FileExistsError("Existing training data")
    check = (
        tree
        | c.common()
        | s.bindings(
            s.P / "prepare.py",
            VOC,
            s.M / "shape_names.py",
            "research/stream_filter.py",
            "radial/stream_codec.py",
            *[c.BASE / "documents" / (group + ".json") for group in GROUPS],
        )
    )
    codec = StreamCodec.load(VOC)
    guard = Veto(guard_lines(q))
    print("veto", guard.stats, flush=True)
    stats = {}
    freq = np.zeros(EMPTY + 1, dtype=np.int64)
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp) / "alphabet"
        folder.mkdir(mode=0o700)
        for group in GROUPS:
            stats[group] = collect(originals(group, codec), guard, folder, group, freq)
            print(group, stats[group], flush=True)
        chars, drawings, rejections = alphabet(freq)
        labels = np.array([0] + list(map(ord, chars[1:])), dtype=np.int32)
        if drawings.shape != (2, s.V, 20, 20) or drawings.dtype != np.uint8:
            raise ValueError("Palette")
        np.savez_compressed(folder / "atlas.npz", labels=labels, ink=drawings)
        files, counts = compile_streams(folder, chars, stats)
        files["atlas.npz"] = c.sha(folder / "atlas.npz")
        s.check(files, folder)
        c.verify(check)
        folder.rename(BANK)
    serial = Path(aho.__file__).parent
    s.finish(
        "train-data",
        t,
        check,
        enrol=pin,
        counts=counts,
        groups=stats,
        alphabet=dict(
            classes=len(chars),
            unassigned=0,
            han=int(((labels >= 0x4E00) & (labels <= 0x9FFF)).sum()),
            rejections=rejections,
            printable_each_face=len(chars) - 1,
            shape=list(drawings.shape),
        ),
        exclusion=guard.stats,
        files=files,
        unique_characters_before_mapping=int(np.count_nonzero(freq[:EMPTY])),
        versions=dict(
            unicode=unicodedata.unidata_version,
            opencv=cv2.__version__,
            matcher={p.name: c.sha(p) for p in serial.glob("*.so")},
            numpy=np.__version__,
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
