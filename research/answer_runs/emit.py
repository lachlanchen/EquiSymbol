"""Write with the old and trained bodies before opening any evaluation answer."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import torch
from safetensors.torch import load_file

from equisymbol.answer_runs import decoder
from equisymbol.answer_runs.tape import rotary, BARRIER
from equisymbol.phrase_ink import restore
from research.phrase_ink import learn
from . import camera, study as s, course, preflight
from .study import c

CONDITIONS = ("frozen_free", "frozen_page", "trained_free", "trained_page")
BOOK = "emissions.jsonl.gz"
FILES = "packets.zip"
LIMIT = 4096
COUNT = 20
CODE = [
    *preflight.CODE,
    s.R / "fit.py",
    s.R / "emit.py",
    s.R / "camera.py",
    s.E / "decoder.py",
]


def units(photos, tape):
    seen = {}
    pages = {}
    with ZipFile(s.file(photos, camera.INK)) as z:

        def find(k):
            if k not in seen:
                blob = z.read(k + ".eqr")
                assert c.digest(blob) == k
                pages[k] = blob
                seen[k] = tape.observed(blob)
            return seen[k]

        for v in s.rows(photos, camera.SOURCES):
            left, right = v["page"], v["question"]
            if not left or not right:
                yield v, None, None
            else:
                question = tape.example(find(left), find(right))
                yield v, question, pages[left]


def groups(inputs, cap=LIMIT, count=COUNT):
    current = []
    for i, (v, x, raw) in sorted(
        enumerate(inputs), key=lambda p: len(p[1][1].line) if p[1][1] else 0
    ):
        if not x or not x.within:
            continue
        if current and (
            (len(current) + 1) * len(x.line) > cap or len(current) >= count
        ):
            yield current
            current = []
        current.append(i)
    if current:
        yield current


def fields(q, obs):
    if q:
        obs["inputs"] += len(q.line)
        obs["page"] += len(q.page)
        obs["question"] += len(q.question)
        bad = q.blocked()
        obs["unknown_page"] += bad["page"]
        obs["unknown_question"] += bad["question"]
        obs["affected"] += int(any(bad.values()))
        return dict(
            missing="width" if not q.within else None,
            barriers=bad,
            groups=[q.left, q.right],
            positions=len(q.line),
            cells=[len(q.page), len(q.question)],
        )
    return dict(missing="input")


def interval(index, frames):
    return [
        decoder.Frames(
            index,
            x,
            blob,
            decoder.Page(index.abc.paths, index.abc.indices, x.page, barrier=BARRIER),
        )
        for _, x, blob in frames
    ]


def collect(answers, save, b):
    for answer in answers:
        for key in ("packet", "quote"):
            raw = answer[key]
            if raw:
                answer[key] = save(raw)
        b[answer["status"]] += 1
        b["issued"] += 1
        b["marks"] += answer["glyphs"]
        b["located"] += bool(answer["matches"])
        b["ambiguous"] += answer["matches"] > 1
        b["steps"] += len(answer["decisions"])
        b["constrained"] += sum(r["action"] != r["free"] for r in answer["decisions"])
        yield answer


@torch.no_grad()
def main(pin, source):
    t, b = s.begin(
        "outputs",
        *CODE,
        c.check(s.path("fit"), pin),
        c.check(s.path("camera"), source),
        gpu=True,
    )
    fit = s.read("fit", pin)
    raw = s.read("camera", source)
    assert fit["bank"] == s.IDENTITY["bank"] and fit["base"] == restore.WEIGHTS
    tape = course.tapes()
    articles = list(units(raw, tape))
    assert len(articles) == raw["inputs"] == 1910
    stats = Counter()
    output = []
    for i, (record, q, _) in enumerate(articles):
        assert record["index"] == i
        output.append(dict(**record, **fields(q, stats), arms={}))
    tasks = list(groups(articles))
    retained = sum(map(len, tasks))
    missing = Counter(v["missing"] for v in output if v["missing"])
    assert retained + sum(missing.values()) == len(articles)
    print("ready", len(tasks), retained, missing, stats, flush=True)
    board = s.earlier.energy.energy()
    tick = perf_counter()
    body = rotary(restore.restore(tape.abc, seed=s.SEED))
    assert learn.signature(body) == fit["initial"]
    body.load_delta(load_file(str(s.file(fit, learn.WEIGHTS))))
    assert learn.signature(body) == fit["terminal"] and body.count() == fit["params"]
    body.eval()
    pen = decoder.Writer(tape, body)
    torch.cuda.synchronize()
    load = perf_counter() - tick
    measure = {}
    seen = set()

    def pack(fp):
        with ZipFile(fp, "w") as archive:

            def store(blob):
                h = c.digest(blob)
                if h not in seen:
                    archive.writestr(ZipInfo(h + ".eqr"), blob)
                    seen.add(h)
                return h

            for label in CONDITIONS:
                training, method = label.split("_")
                body.enable(training == "trained")
                tally = Counter()
                start = perf_counter()
                for j, which in enumerate(tasks):
                    pages = interval(tape, [articles[i] for i in which])
                    answers = pen.batch(pages, method)
                    for i, a in zip(which, collect(answers, store, tally), strict=True):
                        output[i]["arms"][label] = a
                    if (j + 1) % 32 == 0:
                        print(
                            label,
                            j + 1,
                            len(tasks),
                            tally["issued"],
                            round(perf_counter() - start, 1),
                            flush=True,
                        )
                torch.cuda.synchronize()
                assert tally["issued"] == retained
                measure[label] = dict(seconds=perf_counter() - start, **tally)
                print(label, measure[label], flush=True)

    files = {FILES: c.install(s.W / FILES, pack), BOOK: c.rows(s.W / BOOK, output)}
    assert all(
        (v["missing"] and not v["arms"])
        or (not v["missing"] and tuple(v["arms"]) == CONDITIONS)
        for v in output
    )
    s.finish(
        "outputs",
        t,
        b,
        board=board,
        files=files,
        camera=source,
        fit=pin,
        weights=fit["terminal"],
        bank=fit["bank"],
        inputs=len(articles),
        issued=retained,
        excluded=dict(missing),
        load_s=load,
        units=len(tasks),
        limit=LIMIT,
        maximum=COUNT,
        packets=len(seen),
        fields=dict(stats),
        measures=measure,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
