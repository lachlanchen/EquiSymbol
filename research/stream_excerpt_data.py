"""Stream one complete dictionary pass to the native mixed alphabet.

The training process needs these numerical arrays only. Keys, unedited
replies and every source address for the independent audit stay private.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import sys
import gzip
import numpy as np
import orjson

from radial.stream_codec import StreamCodec, V
from radial.stream_edition import portfolio
from radial.stream_atlas import normalize, luminance
from radial.stream_local_words import lexicon
from radial.stream_shelf import normalized
from research import stream_excerpt_panel as source
from research import stream_excerpt_controls as controls
from research import stream_edition_data as previous
from research import stream_dialogue_panel as dialogue
from research import stream_entry_pairs as pairs
from research.stream_excerpt_exercises import lessons
from research.stream_history_pairs import h
from research.stream_legend import read, write, sha
from research.stream_shelf import reader, scan, SHELF
from research.stream_instructions import HAZARD, LOOP
from research.emit_stream_inline import cpu, receipt

CONTROLS = "d578361e42a1576d7fdc736270ac63dffa33a428658b63ac93974c9316fd2476"
FILE = source.OUT / "training.json"
FOLDER = source.HERE / "fit"
SEED = 848105
FILES = [
    controls.REPORT,
    source.REPORT,
    previous.CORPUS,
    previous.CODEC,
    controls.PLAN,
    "research/stream_excerpt_data.py",
    "research/stream_excerpt_exercises.py",
    "research/stream_complete_sentences.py",
    "research/stream_excerpt_controls.py",
    "research/stream_excerpt_panel.py",
    "research/stream_edition_data.py",
    "research/stream_entry_pairs.py",
    "research/stream_questions.py",
    "research/stream_instructions.py",
    "research/stream_shelf.py",
    "radial/stream_atlas.py",
    "radial/stream_shelf.py",
    "radial/stream_codec.py",
    "radial/stream_folio.py",
    "radial/stream_local_words.py",
    "radial/stream_edition.py",
]


def bindings():
    if (
        not __debug__
        or sha(controls.REPORT) != CONTROLS
        or sha(source.REPORT) != controls.PANEL
        or sha(controls.PLAN) != controls.REG
    ):
        raise ValueError("Unregistered data release")
    assert sha(previous.CORPUS) == source.PUBLIC[previous.CORPUS]
    assert read(previous.CORPUS)["archive"][dialogue.PRIOR.name] == sha(dialogue.PRIOR)
    return {str(f): sha(f) for f in FILES}


def exclusions():
    report, questions = source.sources(controls.PANEL)
    meta, supplement = controls.inputs(CONTROLS)
    skip = {k: set(v) for k, v in read(source.BLOCK).items()}
    regs = read(pairs.PUBLIC_DATA)["splits"]["fit"]["cases"]
    skip["families"].update(p["family"] for p in regs)
    skip["questions"] = {q["sha"] for q in [*questions, *supplement]}
    skip["records"] = {p["record"] for p in [*report["roster"], *meta["roster"]]}
    _, prior_q, _ = dialogue.protect.excluded()
    skip["questions"].update(prior_q)
    skip["questions"].update(q["sha"] for r in read(dialogue.REPORT)["panel"] for q in r["queries"])
    return skip


class Data(previous.Schedule):
    def __init__(self, folder=FOLDER):
        self.idx = np.load(folder / "index.npy", allow_pickle=False)
        self.ids = np.memmap(folder / "tokens", mode="r", dtype="<u2")
        self.bank = np.memmap(folder / "addresses", mode="r", dtype="<u4")
        self.lengths = self.idx["prompt"] + self.idx["reply"] - 1
        assert int(self.lengths.max()) <= 1024 and not len(self.idx) % 2
        assert not self.idx["task"][::2].any() and self.idx["task"][1::2].all()
        assert len(self.ids) == int(self.lengths.sum()) + len(self.lengths)
        assert len(self.bank) == int(self.idx["unique"].sum())

    def groups(self, epoch):
        assert epoch == 1
        rng = np.random.default_rng(SEED)
        entries = []
        for multi in (False, True):
            a = np.flatnonzero((self.idx["unique"] > 0) == multi)
            rng.shuffle(a)
            indices = a[np.argsort(self.lengths[a] // 16, kind="stable")]
            entries.extend(indices[i : i + 32] for i in range(0, len(indices), 32))
        rng.shuffle(entries)
        return entries


def tokenize(lookup, page, e):
    return previous.bind(lookup, page, e)


class Store:
    def __init__(self, folder, shelf, skip):
        self.shelf = shelf
        self.skip = skip
        self.root = folder
        self.stats = defaultdict(Counter)
        self.codes = StreamCodec.load(previous.CODEC)
        self.encode = lexicon(self.codes)
        self.old = {orjson.loads(x)["head"] for x in dialogue.PRIOR.open("rb")}
        self.seen = set()
        self.tiles = {}
        self.images = []
        self.addr = []
        self.frames = []
        self.written = 0
        self.rout = (folder / "tokens").open("wb")
        self.ledger = gzip.GzipFile(
            filename=str(folder / "links.jsonl.gz"), mode="wb", compresslevel=2, mtime=0
        )
        self.index = (folder / "index").open("wb")
        self.blocks = 0

    def add(self, b, task, addresses):
        base = len(self.addr)
        self.addr.extend(addresses)
        word = np.asarray(b.prompt + b.target, dtype="<u2")
        assert len(addresses) == len(b.objects) and word.max() < V + len(addresses)
        self.rout.write(word.tobytes())
        self.frames.append(
            (
                self.written,
                len(b.prompt),
                len(b.target),
                base,
                len(addresses),
                0 if not addresses else len(b.positions),
                previous.TASKS.index(task),
            )
        )
        self.written += len(word)
        if len(self.frames) >= 8192:
            self.flush()

    def flush(self):
        self.index.write(np.asarray(self.frames, dtype=previous.DT).tobytes())
        self.frames = []

    def images_for(self, page):
        selected = portfolio(page)
        if not selected:
            return {}
        cells = dialogue.views(self.shelf, selected)
        data = {}
        shapes = set()
        for source_item, cell in zip(selected, cells, strict=True):
            values = normalize(luminance(cell))
            key = h(values.tobytes())
            if key in shapes or cell.digest in self.skip["raw"] or key in self.skip["planes"]:
                return None
            shapes.add(key)
            data[source_item["stage"]] = (cell.digest, values)
        return data

    def address(self, pictures, drawings):
        out = []
        for p in pictures:
            key, values = drawings[p["stage"]]
            j = self.tiles.setdefault(key, len(self.tiles))
            if j == len(self.images):
                self.images.append(values)
            out.append(j)
        return tuple(out)

    def run(self, i, title, page):
        c = self.stats
        c["pages"]["all"] += 1
        assert normalized(page.head) == title
        if page.group in self.skip["families"] or h(page.head) in self.skip["heads"]:
            c["pages"]["protected"] += 1
            return
        text = page.text()
        if len(page.head) > 96 or not page.head.isprintable() or not title:
            c["pages"]["unsupported_head"] += 1
            return
        if (
            any(x in text for x in ("\0", "\ufffd", "\ufffc"))
            or HAZARD.search(text)
            or LOOP.search(text)
        ):
            c["pages"]["unsuitable_text"] += 1
            return
        printed = h(text)
        if printed in self.skip["records"]:
            raise ValueError("Unblocked reference")
        drawings = self.images_for(page)
        if drawings is None:
            c["pages"]["shared_or_ambiguous"] += 1
            return
        used = False
        questions = set()
        for lesson in lessons(page, self.codes, page.head in self.old):
            e = lesson.example
            if h(e.question) in self.skip["questions"] or e.question in questions:
                c["excluded_request"]["prior_question"] += 1
                continue
            if HAZARD.search(e.question) or LOOP.search(e.question):
                c["excluded_request"]["unsuitable_question"] += 1
                continue
            bound = tokenize(self.encode, page, e)
            if bound is None:
                c["excluded_request"]["length"] += 1
                continue
            search, reply = bound
            addr = self.address(e.images, drawings)
            assert reply.objects == tuple(range(len(addr))) and search.objects == ()
            self.add(search, "title", ())
            self.add(reply, e.kind, addr)
            c["lesson"][lesson.split] += 1
            c["task"][e.kind] += 1
            c["language"][("en", "zh")[e.language]] += 1
            c["intermediate"]["n_images_out"] += sum(isinstance(x, int) for x in e.answer.pieces)
            c["intermediate"]["n_images_in"] += len(addr)
            if not used:
                used = True
                self.seen.add(page.group)
                c["visible_source"].update({k["source"] for k in page.sections})
            if lesson.cut:
                c["clipped"][lesson.split] += 1
            c["target_source"].update(s.source for s in e.facts)
            c["field"].update(s.field for s in e.facts)
            self.ledger.write(
                orjson.dumps(
                    (
                        i,
                        printed,
                        e.subject,
                        e.question,
                        lesson.split,
                        e.kind,
                        e.language,
                        tuple(p["stage"] for p in e.images),
                        e.answer.pieces,
                        [(f.field, f.section, f.text) for f in e.facts],
                    ),
                    option=orjson.OPT_APPEND_NEWLINE,
                )
            )
            questions.add(e.question)
        c["pages"]["used" if used else "no_request"] += 1
        if used:
            c["questions_per_page"][str(len(questions))] += 1

    def finish(self):
        self.flush()
        for f in (self.index, self.ledger, self.rout):
            f.close()
        raw = self.root / "index"
        idx = np.fromfile(raw, dtype=previous.DT)
        np.save(self.root / "index.npy", idx)
        raw.unlink()
        np.save(self.root / "ink.npy", np.stack(self.images))
        write(self.root / "pictures.json", list(self.tiles))
        np.asarray(self.addr, dtype="<u4").tofile(self.root / "addresses")
        corpus = Data(self.root)
        n = len(corpus.idx)
        summary = {k: dict(sorted(a.items())) for k, a in self.stats.items()}
        assert n == 2 * sum(self.stats["lesson"].values()) and n == 2 * sum(
            int(k) * v for k, v in summary["questions_per_page"].items()
        )
        a = summary["pages"]
        assert a["all"] == sum(x for k, x in a.items() if k != "all")
        return dict(
            counts=summary,
            requests=n // 2,
            families=len(self.seen),
            images=len(self.tiles),
            positions=int(corpus.lengths.sum()),
            supervised=int(idx["reply"].sum()),
            maximum_prompt=int(idx["prompt"].max()),
            maximum_reply=int(idx["reply"].max()),
            order=corpus.seal(1),
            assets={k.name: sha(k) for k in sorted(self.root.iterdir())},
        )


def checked(pin):
    if not pin or sha(FILE) != pin:
        raise ValueError("Need the actual sealed corpus")
    x = read(FILE)
    if x["bindings"] != bindings() or not all(sha(FOLDER / f) == s for f, s in x["assets"].items()):
        raise ValueError("Data changed")
    return x


def main(plan):
    start = perf_counter()
    cg = cpu()
    assert plan == controls.REG and not FILE.exists() and not FOLDER.exists()
    registered = bindings()
    skip = exclusions()
    with TemporaryDirectory(dir=source.HERE) as temp, reader() as db:
        root = Path(temp)
        output = Store(root, db, skip)
        for i, (head, page) in enumerate(scan(SHELF / "fit.db")):
            output.run(i, head, page)
            if (i + 1) % 25000 == 0:
                print(i + 1, dict(output.stats["pages"]), round(perf_counter() - start, 2), flush=True)
        counts = output.finish()
        assert bindings() == registered
        root.rename(FOLDER)
    counts.update(
        bindings=registered,
        seed=SEED,
        blocked={k: len(v) for k, v in skip.items()},
        cost=receipt(cg, start),
    )
    write(FILE, counts)
    print("sealed", sha(FILE), counts["requests"], counts["order"], counts["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
