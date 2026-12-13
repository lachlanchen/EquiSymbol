"""Build one prompt corpus and two permutations of exactly the same answer tokens."""

from __future__ import annotations
import gzip
import sys
import random
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

import numpy as np
import orjson

from radial.stream_codec import END, V
from radial.stream_edition import portfolio
from research import stream_excerpt_data as base
from research import stream_order_questions as qs
from research import stream_order_pairs as books
from research.stream_legend import read, sha, write
from research.stream_history_pairs import h
from research.stream_excerpt_exercises import fields
from research.emit_stream_inline import cpu, receipt

QUESTIONS = "5674f9d35a1a7e20a4b565178e6569954d0c11be8747c8ef9632371affe59829"
FILE = qs.PUB / "materials.json"
FOLDER = qs.PRIVATE / "study"
MODES = ("late", "early")


def pins():
    if not __debug__ or sha(qs.QUESTIONS) != QUESTIONS:
        raise ValueError("Unsealed questions")
    dependencies = [
        "research/stream_order_training.py",
        "research/stream_order_pairs.py",
        "research/stream_questions.py",
        "research/stream_excerpt_exercises.py",
        "research/stream_complete_sentences.py",
        "research/stream_edition_data.py",
        "radial/stream_edition.py",
        "radial/stream_local_words.py",
        qs.QUESTIONS,
        base.SHELF / "fit.db",
    ]
    return {**qs.bindings(), **base.bindings(), **{str(p): sha(p) for p in dependencies}}


def new_pages():
    # Entirely inside the previous continuation fit. For the non-illustrated
    # entries keep the original field exercises on a deterministic sub-sample.
    info = base.checked(qs.TRAIN)
    selected = {}
    with gzip.open(base.FOLDER / "links.jsonl.gz", "rb") as f:
        count = 0
        for line in f:
            i, record, _, _, _, _, _, stages, *_ = orjson.loads(line)
            if stages or int(record[:8], 16) % 12 == 1:
                assert selected.setdefault(i, record) == record
            count += 1
        assert count == info["requests"]
    return selected


def rearrange(ids, index, cuts):
    """Swap complete blocks, retaining every byte address and image action."""
    assert len(cuts) * 2 == len(index)
    starts = index["start"][1::2].astype(np.int64) + index["prompt"][1::2]
    sizes = index["reply"][1::2].astype(np.int64)
    if cuts.shape != (len(starts), 3) or not np.all(cuts.sum(1) + 1 == sizes):
        raise ValueError("Wrong block boundaries")
    out = np.array(ids, copy=True)
    for i in np.flatnonzero((cuts[:, 1] > 0) & (cuts[:, 2] > 0)):
        head, pictures, quote = map(int, cuts[i])
        a = int(starts[i]) + head
        b = a + pictures
        z = b + quote
        assert ids[z] == END and np.any(ids[a:b] >= V) and not np.any(ids[b:z] >= V)
        out[a : a + quote] = ids[b:z]
        out[a + quote : z] = ids[a:b]
    return out


class Data(base.Data):
    def __init__(self, mode, folder=FOLDER):
        super().__init__(folder)
        if mode == "early":
            self.ids = rearrange(self.ids, self.idx, np.load(folder / "lengths.npy", allow_pickle=False))
        elif mode != "late":
            raise ValueError("Choose early or late")


class Corpus(base.Store):
    def __init__(self, folder, db, skip, forbidden):
        super().__init__(folder, db, skip)
        self.forbidden = forbidden
        self.cuts = []

    def page(self, i, page, record):
        assert record == h(page.text()) and record not in self.skip["records"]
        assert h(page.head) not in self.skip["heads"] and page.group not in self.skip["families"]
        bank = portfolio(page)
        drawings = self.images_for(page)
        assert drawings is not None
        used = set()
        c = self.stats
        c["pages"]["all"] += 1

        def push(task, group):
            candidates = []
            names = set()
            for a in group:
                q = a.question
                key = qs.clean(q)
                if (
                    key in names
                    or key in used
                    or key in self.forbidden
                    or h(q) in self.skip["questions"]
                ):
                    c["dropped_groups"]["duplicate"] += 1
                    return
                names.add(key)
                if base.HAZARD.search(q) or base.LOOP.search(q):
                    c["dropped_groups"]["unsuitable"] += 1
                    return
                if task == "field":
                    calls = base.tokenize(self.encode, page, a)
                    item = (*calls, (len(calls[1].target) - 1, 0, 0)) if calls else None
                    refs = a.facts
                else:
                    item = a.bind(self.encode, page)
                    refs = a.refs
                if not item:
                    c["dropped_groups"]["budget"] += 1
                    return
                search, reply, cut = item
                assert sum(cut) == len(reply.target) - 1 and reply.target[-1] == END
                assert a.images == group[0].images
                candidates.append((a, search, reply, cut, refs))
            if not candidates:
                return
            group_id = len(self.cuts)
            for a, search, reply, cut, refs in candidates:
                addresses = self.address(a.images, drawings)
                assert reply.objects == tuple(range(len(addresses)))
                self.add(search, "title", ())
                self.add(reply, a.kind, addresses)
                self.cuts.append(cut)
                uses = [(r.field, r.section, r.text) for r in refs]
                for r in refs:
                    assert page.sections[r.section - 1]["facts"][r.field].startswith(r.text)
                self.ledger.write(
                    orjson.dumps(
                        (
                            i,
                            record,
                            group_id,
                            task,
                            a.question,
                            a.language,
                            [x["stage"] for x in a.images],
                            uses,
                            list(a.indices) if task != "field" else [],
                        ),
                        option=orjson.OPT_APPEND_NEWLINE,
                    )
                )
                c["lesson"][task] += 1
                c["task"][a.kind] += 1
                c["language"][("en", "zh")[a.language]] += 1
                c["target_source"].update(r.source for r in refs)
                c["images"]["out"] += sum(v >= V for v in reply.target)
                c["images"]["in"] += len(addresses)
                if cut[-1]:
                    c["reordered"][task] += 1
            c["groups"][task] += 1
            used.update(names)

        for task, group in books.patterns(page):
            push(task, group)
        if int(record[:8], 16) % 12 == 1:
            generator = random.Random(int(h("excerpts/848104/" + page.head)[:16], 16))
            for lesson in fields(page, bank, self.codes, generator):
                push("field", (lesson.example,))
        c["pages"]["used" if used else "no_examples"] += 1
        if used:
            self.seen.add(page.group)
            c["questions_per_page"][str(len(used))] += 1

    def finish(self):
        np.save(self.root / "lengths.npy", np.array(self.cuts, "<u2"))
        stats = super().finish()
        assert stats["requests"] == len(self.cuts)
        return stats


def verify(external):
    if not external or external != sha(FILE):
        raise ValueError("Expected material receipt")
    info = read(FILE)
    if info["bindings"] != pins() or any(sha(FOLDER / file) != v for file, v in info["assets"].items()):
        raise ValueError("Inputs changed")
    return info


def main(questions):
    start = perf_counter()
    cg = cpu()
    fixed = pins()
    assert __debug__ and questions == QUESTIONS and not FILE.exists() and not FOLDER.exists()
    held = qs.cases(questions)[0]
    forbidden = set()
    joint = qs.docs.language()[1]
    for r in held:
        forbidden.add(qs.clean(qs.query(joint, r)))
    del joint
    skip = base.exclusions()
    selected = new_pages()
    print("confirmed", len(selected), len(forbidden), flush=True)
    with TemporaryDirectory(dir=qs.PRIVATE) as name, base.reader() as store:
        tmp = Path(name)
        out = Corpus(tmp, store, skip, forbidden)
        for i, (_, page) in enumerate(base.scan(base.SHELF / "fit.db")):
            record = selected.get(i)
            if record is not None:
                out.page(i, page, record)
            if (i + 1) % 75000 == 0:
                print(i + 1, len(out.cuts), round(perf_counter() - start, 2), flush=True)
        stats = out.finish()
        assert len(selected) == stats["counts"]["pages"]["all"]
        assert pins() == fixed
        tmp.rename(FOLDER)
    write(FILE, dict(**stats, bindings=fixed, held=len(held), cost=receipt(cg, start)))
    print(
        "sealed",
        sha(FILE),
        stats["requests"],
        stats["positions"],
        stats["supervised"],
        stats["counts"]["lesson"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
