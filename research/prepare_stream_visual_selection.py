"""Materialize the shared training schedule without reading the evaluation keys."""

from __future__ import annotations
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from functools import lru_cache
from collections import Counter
from hashlib import sha256
import sys
import numpy as np

from radial.stream_selection_input import Palette, as_query, spelling, intervals, CELLS, INTERVAL
from radial.stream_codec import PICTURE, START, USER, ASSISTANT, END, SOURCE, READ, V
from research import reserve_stream_visual_selection as panel
from research import marks_stream_visual_selection as marks
from research import stream_mixed_material as prior
from research import stream_excerpt_data as titles
from research.stream_held import norm
from research.stream_legend import ASSETS, sha, read, write
from research.emit_stream_inline import cpu, receipt

SOURCES = "88123410c809c6963e2e229edb4083029f119b58dce4bb35c377d892d9f5dff9"
METHOD = "3ddcc3bf2d185027edb8d411cfc9b10bf6c1d4da2fc0a1c8f5a5cd5db2225cf6"
TITLES = "7fe336f15d9eb225f1696c4c3ee1bcd69d6f30f7ee91496f55f59cbf76cf73e3"
REPLAY = "790d615ecadd22d0fa66a263546f2c40ce4322715bd607bd5e186ae089724ec3"
BASE = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"
SEED = 849102
NAMES = ("en", "zh", "title")
VIEWS = ("typed", "mixed", "print")
ASSISTANT_FILE = panel.OUT.parent / "assistant" / "model.json"
TITLE_CHECK = panel.OUT.parent / "excerpts" / "training-replay.json"
PROTOCOL = panel.OUT / "learning.md"
MATERIAL = panel.OUT / "material.json"
FOLDER = panel.HERE / "training"
SHUFFLE = ("typed", "mixed", "print", "mixed", "typed")
PINS = [
    panel.REPORT,
    PROTOCOL,
    titles.FILE,
    TITLE_CHECK,
    ASSISTANT_FILE,
    prior.chat.RELEASE,
    ASSETS / "bytes.json",
    "research/prepare_stream_visual_selection.py",
    "research/stream_mixed_material.py",
    "research/stream_excerpt_data.py",
    "research/stream_held.py",
    "research/stream_episodes.py",
    "radial/stream_selection_input.py",
    "radial/stream_codec.py",
    "radial/stream_actions.py",
    "radial/stream_folio.py",
    "radial/stream_tape.py",
    "radial/stream_spot.py",
    "radial/stream_raster.py",
]
DT = np.dtype(
    [(k, "<u4") for k in ("cells", "tokens", "targets", "row")]
    + [(k, "<u2") for k in ("q", "n", "m", "count", "source")]
    + [(k, "u1") for k in ("task", "view", "turn")]
)
MAX_TITLES = 131072


def pins():
    if not __debug__ or any(
        sha(f) != s
        for f, s in [
            (panel.REPORT, SOURCES),
            (PROTOCOL, METHOD),
            (titles.FILE, TITLES),
            (TITLE_CHECK, REPLAY),
            (ASSISTANT_FILE, BASE),
            (prior.chat.RELEASE, prior.CHAT),
        ]
    ):
        raise ValueError("Unexpected source")
    return {str(f): sha(f) for f in PINS}


def entries(codec):
    for name, j, rows, table, stream in prior.retained():
        if not name.startswith("spans/"):
            continue
        task = {"spans/squad-doc": "en", "spans/cmrc-doc": "zh"}[name]
        for r in rows:
            i, n, row = map(int, (r["offset"], r["n"], r["row"]))
            s = table[row]
            assert i == int(s["offset"]) and n == int(s["n"])
            ids = (stream[i : i + n] & (V - 1)).tolist()
            doc = prior.content(PICTURE if PICTURE in ids else SOURCE, ids, codec)
            yield (
                task,
                j,
                row,
                prior.content(USER, ids, codec),
                doc,
                prior.content(ASSISTANT, ids, codec),
            )
    titles.checked(TITLES)
    a = titles.Data()
    rng = np.random.default_rng(SEED)
    chosen = rng.permutation(len(a.idx) // 2)[:MAX_TITLES] * 2
    for i in chosen:
        e = a.idx[i]
        start = int(e["start"])
        p = int(e["prompt"])
        raw = a.ids[start : start + p + int(e["reply"])].tolist()
        assert not e["task"] and raw[0] == START and raw[p - 2 : p] == [END, READ] and raw[-1] == END
        if raw[1] != USER:
            yield "title", 0, int(i), None, None, None
            continue
        yield "title", 0, int(i), codec.decode(raw[2 : p - 2]), "", codec.decode(raw[p:-1])


def held_words():
    rows = panel.inputs(SOURCES)
    return {norm(t) for r in rows for t in (r["context"], *r["questions"])}


def salt(task, j, row, turn):
    return f"visual-selection/train/{task}/{j}/{row}/{turn}"


def valid(question, source, target, forbidden):
    if question is None:
        return "side_evidence"
    if (
        not question
        or not target
        or not 1 <= len(target) <= INTERVAL
        or len(question) + len(source) > CELLS
    ):
        return "size"
    if target not in (source or question):
        return "not_literal"
    if "[G" in source or "\ufffc" in source + question:
        return "placeholder"
    if norm(question) in forbidden or (source and norm(source) in forbidden):
        return "exposure"


class Material:
    def __init__(self, folder, codec, joint):
        self.path = folder
        self.forbidden = held_words()
        self.face = marks.Face("teach")
        self.palette = Palette(joint)
        self.align = spelling(codec)
        self.render = lru_cache(maxsize=65536)(self.render)

        self.usage = Counter()
        self.screened = Counter()
        self.physical = Counter()
        self.counter = Counter()
        self.record = Counter()

        self.n = self.m = self.y = 0
        self.files = tuple((folder / x).open("wb") for x in ("index", "visual", "tokens", "targets"))
        self.index = []

    def render(self, c):
        face = self.face.cell(c)
        if face is None:
            return None
        a = self.palette.add(self.palette.joint.alphabet.spelling.cell(c))
        b = self.palette.add(face)
        assert self.palette.identities[a] == c and self.palette.identities[b] is None
        return a, b

    def trace(self, task, j, row, q, p, a, forms, turn):
        kind = SHUFFLE[turn]
        key = salt(task, j, row, turn)
        choice = {
            c: pair[int(kind == "print" or (kind == "mixed" and marks.mixed(key, c)))]
            for c, pair in forms.items()
        }
        question = tuple(map(choice.__getitem__, q))
        passage = tuple(map(choice.__getitem__, p))
        target = tuple(map(choice.__getitem__, a))
        query = as_query(self.align, self.palette, question, passage)
        matches = intervals(passage or question, target, len(q) if p else 0)
        assert len(matches)
        return query, matches

    def keep(self, task, j, row, q, p, a):
        reason = valid(q, p, a, self.forbidden)
        if reason:
            return reason
        forms = {c: self.render(c) for c in sorted(set(q + p))}
        if None in forms.values():
            return "unavailable_outline"
        turns = (
            [int(marks.digest(salt(task, j, row, "pick"))[:12], 16) % 5] if task == "title" else range(4)
        )
        drafts = []
        try:
            for turn in turns:
                query, matches = self.trace(task, j, row, q, p, a, forms, turn)
                drafts.append((turn, query, matches))
        except ValueError as e:
            if "1,024 pieces" in str(e):
                return "language_length"
            raise
        self.physical[task] += 1
        for turn, v, matches in drafts:
            n, m, y = len(v.visual), len(v.words), len(matches)
            assert max(self.n + n, self.m + m, self.y + y) < 2**32
            self.files[1].write(v.visual.tobytes())
            self.files[2].write(v.words.tobytes())
            self.files[3].write(matches.tobytes())
            self.index.append(
                (
                    self.n,
                    self.m,
                    self.y,
                    row,
                    len(q),
                    n,
                    m,
                    y,
                    j,
                    NAMES.index(task),
                    VIEWS.index(SHUFFLE[turn]),
                    turn,
                )
            )
            self.n += n
            self.m += m
            self.y += y
            if len(self.index) >= 4096:
                self.flush()
            repeat = repetitions(NAMES.index(task), turn)
            self.usage[task + "_" + SHUFFLE[turn]] += repeat
            self.record["requests"] += repeat
            self.record["with_multiple_addresses"] += int(y > 1) * repeat
            self.record["visible_cells"] += int(n) * repeat
            self.record["language_pieces"] += int(m) * repeat
            self.record["answer_cells"] += len(a) * repeat
        return "retained"

    def flush(self):
        if self.index:
            self.files[0].write(np.asarray(self.index, dtype=DT).tobytes())
            self.index.clear()

    def run(self, codec):
        try:
            for i, entry in enumerate(entries(codec), 1):
                task = entry[0]
                self.screened[task] += 1
                self.counter[task + "_" + self.keep(*entry)] += 1
                if i % 20000 == 0:
                    print(i, self.n, self.m, dict(self.physical), flush=True)
            self.flush()
        finally:
            for f in self.files:
                f.close()
        table = self.palette.table()
        assert table.min() >= 0 and table.max() <= 1020
        np.save(self.path / "raster.npy", table, allow_pickle=False)
        return dict(
            screened=dict(self.screened),
            by_reason=dict(self.counter),
            records=dict(self.physical),
            presentations=dict(self.usage),
            train=dict(self.record),
            distinct_cells=len(table) - 1,
            canonical_cells=int(table[:, 0].sum()),
            font=marks.TEACH,
            stored=dict(cells=self.n, tokens=self.m, targets=self.y),
            vocabulary=self.palette.joint.vocab,
        )


def repetitions(task, turn):
    if task == 2:
        return 1
    return (3 if task == 1 else 1) * (2 if turn == 0 else 1)


class Data:
    def __init__(self, folder=FOLDER):
        self.idx = np.memmap(folder / "index", dtype=DT, mode="r")
        self.words = np.memmap(folder / "tokens", dtype="<u2", mode="r")
        self.frames = np.memmap(folder / "visual", dtype="<u2", mode="r").reshape(-1, 3)
        self.gold = np.memmap(folder / "targets", dtype="<u4", mode="r")
        self.table = np.load(folder / "raster.npy", allow_pickle=False)
        t, k = self.idx["task"], self.idx["turn"]
        self.repeat = np.where(t == 2, 1, np.where(t == 1, 3, 1) * np.where(k == 0, 2, 1))
        for x, f in [(self.frames, "n"), (self.words, "m"), (self.gold, "count")]:
            assert len(x) == int(self.idx[f].sum())
        assert self.table.shape[1] == 257

    def batches(self):
        # Bucket by both sequence widths and the question width. All readers
        # get the same updates, including the shorter last batch in each bucket.
        rng = np.random.default_rng(SEED)
        order = np.repeat(np.arange(len(self.idx), dtype="<u4"), self.repeat)
        rng.shuffle(order)
        rows = self.idx[order]
        buckets = (rows["n"].astype("<i8") // 64) * 100000 + rows["m"] // 64 * 128 + rows["q"] // 32
        ids = order[np.argsort(buckets, kind="stable")]
        groups = [ids[k : k + 32] for k in range(0, len(ids), 32)]
        rng.shuffle(groups)
        return groups

    def plan(self):
        batches = self.batches()
        tree = sha256()
        tokens = chars = 0
        for g in batches:
            tree.update(np.asarray([len(g), *g], dtype="<u4").tobytes())
            r = self.idx[g]
            chars += int((int(r["n"].max()) + 15) // 16 * 16 * len(g))
            tokens += int((int(r["m"].max()) + 15) // 16 * 16 * len(g))
        ids = np.concatenate(batches)
        assert np.array_equal(np.bincount(ids, minlength=len(self.idx)), self.repeat)
        return dict(
            requests=len(ids),
            updates=len(batches),
            sha256=tree.hexdigest(),
            padded_tokens=tokens,
            padded_cells=chars,
        )


def authenticate(pin):
    if not pin or sha(MATERIAL) != pin:
        raise ValueError("Missing training seal")
    d = read(MATERIAL)
    assert d["bindings"] == pins() and all(sha(FOLDER / k) == s for k, s in d["assets"].items())
    return d


def prepare(method):
    start = perf_counter()
    cg = cpu()
    if method != METHOD or FOLDER.exists() or MATERIAL.exists():
        raise ValueError("Training sheet or protocol")
    binds = pins()
    codec, joint = prior.language()
    with TemporaryDirectory(dir=panel.HERE) as d:
        dest = Path(d)
        result = Material(dest, codec, joint).run(codec)
        plan = Data(dest).plan()
        assert plan["requests"] == result["train"]["requests"]
        news = {f.name: sha(f) for f in sorted(dest.iterdir())}
        assert binds == pins()
        dest.rename(FOLDER)
    release = dict(
        protocol=method,
        source=SOURCES,
        bindings=binds,
        training=result,
        order=plan,
        assets=news,
        usage=receipt(cg, start),
    )
    write(MATERIAL, release)
    print("trained material", sha(MATERIAL), result, plan, release["usage"])


if __name__ == "__main__":
    prepare(*sys.argv[1:])
