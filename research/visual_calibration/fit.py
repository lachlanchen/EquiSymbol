"""Learn a scale from question glyphs, with the language label hidden at use."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

from equisymbol import visual_calibration as v
from research.quote_or_silence import source as c, train, emit
from research.stream_legend import sha, write
from research.stream_exam_kit import load_rows, save_rows

OUT = Path("evidence/stream-v1/visual-calibration")
HERE = Path("research/visual_calibration")
WORK = Path.home() / ".cache/equisymbol/visual-calibration"
PRIOR = "069d58b61c9629b027bf168cc9f35d425f80dc0c85ad49ce6a16bf5adf1f63fc"
SCALE = "04fb00a4d7909710669b3563b6bccbcc4b470eac9c8005b70dd2cfe6ab94edb3"
FREEZE = "3572503c45bb99156f8047f7c504fabad86d55e90131b6aa38bec8bd80d12ca3"
REPORT = "d4f89bd4e06d40da18bcbdef314000f818ed9a518eb2d0db4f0714b84faae44d"
CHECK = "f300669f5d12d10903415243579ba14b52711d77aeeda66adc3c6074bfe9f861"
PLAN = "389dde5856a95240b04f31ed2547ea20a329245676c55c90f273d331afc04606"
PROOF = "bffb8f1f4ad4210751cc91d8c0fac28fa6d53b2646167fda7bdf59ab0823ed05"
WEIGHT = WORK / "group.json"
PANEL = WORK / "sample.gz"
PUBLIC = OUT / "fit.json"
FIT = WORK / "fit.json"
MODEL = Path("equisymbol/visual_calibration.py")


def source(answers=False):
    return c.verify(PRIOR, targets=answers)


def bindings():
    c.PIN(OUT / "protocol.md", PLAN)
    c.PIN(OUT / "proof.json", PROOF)
    c.PIN(c.OUT / "seal.json", FREEZE)
    c.PIN(c.OUT / "grade.json", REPORT)
    c.PIN(c.OUT / "recount.json", CHECK)
    return dict(
        protocol=PLAN,
        proof=PROOF,
        course=PRIOR,
        calibration=SCALE,
        freeze=FREEZE,
        results=REPORT,
        check=CHECK,
        code=c.ENGINE(
            MODEL,
            HERE / "fit.py",
            c.HERE / "source.py",
            c.HERE / "emit.py",
            c.HERE / "train.py",
            c.MODEL,
            "research/visual_support/course.py",
            "research/visual_evidence/project.py",
            "radial/ilm/paper.py",
        ),
    )


def release(pin):
    r = c.admit(PUBLIC, pin)
    c.PIN(FIT, pin)
    assert r["bindings"] == bindings()
    c.PIN(WEIGHT, r["weight"])
    c.PIN(PANEL, r["sample"])
    return r


class Pictures:
    def __init__(self):
        self.face = c.base.BookInput("trained").symbols.alphabet.spelling
        self.table = {}

    def glyph(self, ch):
        if ch not in self.table:
            key = v.key(self.face.cell(ch))
            assert key is not None
            self.table[ch] = key
        return self.table[ch]

    def ids(self, text):
        return [self.glyph(ch) for ch in text]


def learn():
    inputs = c.read(c.sources.OUT)
    populations = (Counter(), Counter())
    n = 0
    for row in c.project.rows("train", inputs):
        populations[c.sources.LANG.index(row["language"])].update(row["question"])
        n += 1
    assert n == 83148
    encoder = Pictures()

    def counts(d):
        out = Counter()
        for k, n in d.items():
            out[encoder.glyph(k)] += n
        return out

    x = tuple(map(counts, populations))
    w = v.density(x)
    desc = dict(
        distinct=len(w),
        types=[len(a) for a in x],
        total=[sum(a.values()) for a in x],
        shared=len(x[0].keys() & x[1].keys()),
        questions=n,
        identities=len(encoder.table),
    )
    return w, encoder, desc


def calibrate():
    book = train.release(SCALE)
    select = c.base.dataset(c.COURSE)["calibration"]
    assert len(select) == 658 and len(set(select.tolist())) == 658
    pop = c.read(c.sources.OUT)
    chosen = set(select)
    w, encoder, desc = learn()
    with np.load(train.CAL, allow_pickle=False) as z:
        observed = {k: z[k] for k in z.files}
    rows = [x for i, x in enumerate(c.project.rows("calibration", pop)) if i in chosen]
    assert sorted(chosen) == select.tolist()
    assigned = []
    cross = np.zeros((2, 2), int)
    for r, j in zip(rows, observed["languages"], strict=True):
        h = v.group(w, encoder.ids(r["question"]))
        assert c.sources.LANG.index(r["language"]) == j
        cross[j, h] += 1
        assigned.append(h)
    cuts, detail = v.calibrate(observed, assigned, book["rules"])
    assert all(
        cuts[k][j] is not None for k in ("hit", "product", "mass") for j in range(2)
    )
    wrong = 0
    for i, h in enumerate(assigned):
        s = {k: float(a[i]) for k, a in observed.items()}
        wrong += int(
            v.indicators(int(s["languages"]), s, cuts)["primary"]
            != v.indicators(h, s, cuts)["primary"]
        )
    return w, dict(
        train=desc,
        questions=len(rows),
        cross=cross.tolist(),
        cuts=cuts,
        groups=detail,
        changed_on_actual_labels=wrong,
        base=book["parameters"],
        estimated_values=len(w) + 2,
        primary_trainable_and_fixed=book["parameters"] + len(w) + 2,
    )


def candidates(legacy):
    course = c.read(c.sources.OUT)
    gold = load_rows(
        c.sources.PRIVATE / "dev.labels.gz", course["private"]["dev.labels.gz"]
    )
    for x, y in zip(c.pictures.inputs(course), gold, strict=True):
        assert x["id"] == y["id"]
        if x["language"] == "en":
            yield (
                "squad",
                c.pictures.rawsha(x["passage"].encode()),
                x["id"],
                y["absent"],
            )
    xx = load_rows(c.PRIVATE / "transfer.gz", legacy["files"]["transfer.gz"])
    yy = load_rows(c.PRIVATE / "references.gz", legacy["files"]["references.gz"])
    for x, y in zip(xx, yy, strict=True):
        assert x["id"] == y["id"]
        yield (
            x["domain"],
            c.pictures.rawsha(x["passage"].encode()),
            x["id"],
            y["absent"],
        )


def next_batch(cases, old):
    assert c.select(cases) == old
    seen = {r["page"] for r in old}
    new = c.select([r for r in cases if r[1] not in seen])
    assert len(seen) == 128 and len(old) == len(new) == 256
    assert not seen & {r["page"] for r in new}

    def freq(panel):
        return dict(Counter(x["domain"] for x in panel))

    assert freq(old) == freq(new)
    together = [
        dict(row, panel=label)
        for label, panel in enumerate((old, new))
        for row in panel
    ]
    together.sort(key=lambda r: c.digest("mix", r["id"]))
    assert len({x["id"] for x in together}) == 512
    return together, freq(old)


def main(plan, proof):
    t = perf_counter()
    cg = c.bounds(8, False)
    assert (plan, proof) == (PLAN, PROOF)
    codes = bindings()
    if any(k.exists() for k in (WEIGHT, PANEL, PUBLIC, FIT)):
        raise FileExistsError("Calibrated")
    weights, details = calibrate()
    legacy = source(True)
    rows, freq = next_batch(list(candidates(legacy)), emit.panel(legacy))
    panel = save_rows(PANEL, rows)
    write(WEIGHT, weights)
    assert codes == bindings()
    body = dict(
        bindings=codes,
        sample=panel,
        questions_per_panel=freq,
        weight=sha(WEIGHT),
        bytes=WEIGHT.stat().st_size,
        **details,
        cost=c.receipt(cg, t),
    )
    write(FIT, body)
    write(PUBLIC, body)
    pin = sha(PUBLIC)
    assert release(pin) == c.read(FIT)
    assert v.Filter.load(FIT, pin).density == weights
    print(details["cross"], freq, details["cuts"], pin, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
