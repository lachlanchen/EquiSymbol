"""One frozen selection from the actual previous course, with a new alphabet."""

from collections import Counter
import sys
import numpy as np
from equisymbol.phrase_ink.alphabet import Alphabet, DIRECTORY, TOKEN, MAX_WIDTH
from equisymbol.ink_translation.addresses import Surface
from research.following_ink import course as prev, bank as fb, batches
from . import study as s, bank
from .study import c

STORE = "course.i32"
INDEX = "index.i32"
N = 8192
CAP = 2048


def select(ix):
    rng = np.random.default_rng(s.SEED)
    fit = ix[:, prev.IDENT] % 1024 != 0
    ids = [np.where(~fit)[0]]
    for course in range(3):
        which = np.where(fit & (ix[:, prev.COURSE] == course))[0]
        ids.append(rng.choice(which, N, replace=False))
    keep = np.sort(np.concatenate(ids))
    assert len(keep) == len(set(keep)) == 3 * N + 1327
    return keep


def longest(abc, marks):
    marks = tuple(marks)
    i = 0
    while i < len(marks):
        for width in range(min(len(marks) - i, MAX_WIDTH), 0, -1):
            token = abc.indices.get(marks[i : i + width])
            if token is not None:
                yield token
                i += width
                break
        else:
            raise ValueError("Every mark should be in the bank")


def project(ix, data, abc, english, surface, tokenizer):
    reverse = {
        k: bytes.fromhex(w)
        for k, w in zip(english["projection"], english["words"], strict=True)
    }
    alias = {v[0]: i for i, v in enumerate(abc.seeds[: abc.count]) if len(v) == 1}
    projected = {i for i, v in enumerate(abc.seeds[: abc.count]) if len(v) > 1}
    rows = []
    words = []
    stats = [Counter(), Counter()]
    for i, offset, src, count, marks, course in ix.tolist():
        old = data[offset : offset + src].tolist()
        lp = len(english["prefix"])
        rp = len(english["suffix"])
        assert old[:lp] == english["prefix"] and old[-rp:] == english["suffix"]
        raw = b"".join(reverse[j] for j in old[lp:-rp])
        assert len(raw) == marks
        source = abc.read(raw)
        gold = data[offset + src : offset + src + count].tolist()
        assert gold.pop() == 1 and gold
        text = "".join(surface.names[k] for k in gold)
        b = stats[int(i % 1024 == 0)]
        try:
            answer = [
                alias[j] for j in tokenizer.encode(text, add_special_tokens=False).ids
            ]
        except KeyError:
            b["fallback"] += 1
            answer = list(longest(abc, gold))
        assert [k for t in answer for k in abc.paths[t]] == gold
        b["lines"] += 1
        b["marks"] += len(gold)
        b["composed"] += sum(k in projected for k in answer)
        b["inputs"] += len(source)
        b["answers"] += len(answer) + 1
        rows.append([i, len(words), len(source), len(answer) + 1, len(gold), course])
        words.extend(source)
        words.extend(answer)
        words.append(0)
    return (
        np.asarray(rows, dtype="<i4"),
        np.asarray(words, dtype="<i4"),
        list(map(dict, stats)),
    )


def open_data(doc):
    index = np.fromfile(s.file(doc, INDEX), dtype="<i4").reshape(-1, prev.WIDTH)
    data = np.fromfile(s.file(doc, STORE), dtype="<i4")
    assert np.all(np.diff(index[:, prev.IDENT]) > 0)
    assert index[:, prev.SOURCE : prev.TARGET + 1].sum() == len(data)
    table = c.read(s.file(s.read("bank", doc["bank"]), bank.FILE))
    return index, data, Alphabet(table)


def main(pin):
    t, b = s.begin(
        "course",
        s.R / "bank.py",
        s.E / "alphabet.py",
        s.R / "course.py",
        s.old.R / "course.py",
        s.old.R / "bank.py",
        s.old.R / "batches.py",
        s.old.path("course"),
        c.check(s.path("bank"), pin),
    )
    doc = s.read("bank", pin)
    abc = Alphabet(c.read(s.file(doc, bank.FILE)))
    original = s.prior("course")
    assert original["bank"] == s.ARCHIVES["bank"]
    ix, d = prev.open_course(original)
    keep = select(ix)
    grid = Surface(s.old.inventory()["grid"])
    original_bank = c.read(s.old.file(s.prior("bank"), fb.FILE))
    index, data, stats = project(
        ix[keep],
        d,
        abc,
        original_bank,
        grid,
        bank.ordinary(c.read(DIRECTORY / "tokenizer.json", TOKEN)),
    )
    bounds = int((index[:, prev.SOURCE] + index[:, prev.TARGET] - 1).max())
    assert bounds <= 512
    files = {}
    for name, v in ((INDEX, index), (STORE, data)):
        files[name] = c.install(s.W / name, lambda f: f.write(v.tobytes()))
    _, plan = batches.schedule(index, CAP)
    print(bounds, len(plan), stats, flush=True)
    s.finish(
        "course",
        t,
        b,
        bank=pin,
        course=s.ARCHIVES["course"],
        files=files,
        baseline_cap=CAP,
        updates=len(plan),
        roster=c.digest(index[:, 0].astype("<i4").tobytes()),
        train=stats[0],
        calibration=stats[1],
        longest=bounds,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
