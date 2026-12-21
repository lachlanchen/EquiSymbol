"""Paired scores from complete identical-image clusters. No example selection by score."""

from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import sys
import numpy as np
import pyarrow.parquet as pq

from research.visual_dialogue import common as c, grade
from . import study as s, emit, edition, sources, audit

OLD = "acc3f21aa12806e01d4f2ea8afa99a8e9995c0098f4ed70b9bcc1f60a27f2066"
DRAWS = 10000
KEYS = tuple((a, v) for a in s.ARMS for v in s.MODES)
PAIR = tuple(
    ((a, v), (b, v)) for i, a in enumerate(s.ARMS) for b in s.ARMS[:i] for v in s.MODES
) + tuple(((a, s.MODES[0]), (a, s.MODES[1])) for a in s.ARMS)
LEDGER = edition.ROOT / "credit.jsonl.gz"
BREADTH = edition.ROOT / "breadth.jsonl.gz"


def evaluator():
    spec = spec_from_file_location("mmf_text_evaluation", edition.CODE)
    module = module_from_spec(spec)
    # Verify the source itself. Never use a bytecode cache or import model code.
    exec(compile(edition.scoring(), str(edition.CODE), "exec"), module.__dict__)
    return module.TextVQAAccuracyEvaluator()


def authenticate(pin):
    item = s.read("sealed", pin)
    if item["cases"] != 53084:
        raise ValueError("Incomplete joint release")
    outputs = {t: {} for t in emit.STUDIES}
    for study, arm, rows in audit.records(item["emissions"], pictures=False):
        table = {(row["row"], row["view"]): row for row in rows}
        n = s.N * 2 if study == emit.SCENES else s.PREVIOUS
        if len(table) != n or item["replay"][study][arm]["cases"] != n:
            raise ValueError("Missing or duplicated answers")
        outputs[study][arm] = table
    if any(set(m) != set(s.ARMS) for m in outputs.values()):
        raise ValueError("Missing comparison")
    return item, outputs


def references():
    for p in edition.shards():
        for b in pq.ParquetFile(p).iter_batches(
            columns=["question_id", "image_id", "question", "answers"],
            use_threads=False,
        ):
            yield from b.to_pylist()


def value(evaluator, answers, r):
    text = r["text"]
    if not (len(answers) == 10 and all(isinstance(a, str) for a in answers)):
        raise ValueError("Expected ten responses")
    mmf = (
        0.0
        if text is None
        else evaluator.eval_pred_list([dict(pred_answer=text, gt_answers=answers)])
    )
    n = (
        0
        if text is None
        else sum(
            evaluator.answer_processor(text) == evaluator.answer_processor(v)
            for v in answers
        )
    )
    direct = (0.0, 0.3, 0.6, 0.9)[n] if n < 4 else 1.0
    if abs(mmf - direct) > 1e-12:
        raise ArithmeticError("Consensus estimator mismatch")
    usable = bool(r["stop"] in c.STOP and text and text.strip())
    return dict(
        mmf=mmf,
        primary=mmf if usable else 0.0,
        matched=n,
        usable=usable,
        stop=r["stop"],
        unreadable=text is None,
        blank=not (text or "").strip(),
        decisions=len(r["feedback"]),
        glyphs=r["size"],
        visible=r["visible"],
    )


def photos(requests, db):
    score = evaluator()
    for i, (req, truth) in enumerate(zip(requests, references(), strict=True)):
        if not (
            req["id"] == truth["question_id"]
            and req["image_id"] == truth["image_id"]
            and req["question"] == c.digest(truth["question"])
        ):
            raise ValueError("Changed benchmark address")
        yield dict(
            row=i,
            id=req["id"],
            photo=req["rgb"],
            clean=req["clean"],
            scores={
                a: {
                    v: value(score, truth["answers"], db[a][i, v]["record"])
                    for v in s.MODES
                }
                for a in s.ARMS
            },
        )


def retained(db):
    prior = c.closed("panel.json", s.CASES)
    t = "references.jsonl.gz"
    for i, (case, gold) in enumerate(
        zip(c.roster(s.CASES), c.consume(c.W / t, prior["private"][t]), strict=True)
    ):
        assert case["id"] == gold["id"] and all(x.strip() for x in gold["answers"])
        root = {
            k: case.get(k)
            for k in ("id", "task", "subset", "language", "family", "slot", "genre")
        }
        scores = {}
        for a in s.ARMS:
            scores[a] = {}
            for view in c.VIEWS:
                if view == "typed" and case["task"] not in ("reading", "wmt22"):
                    assert (i, view) not in db[a]
                    continue
                x = db[a][i, view]
                images = [
                    case["replacement"] if view == "replacement" else case["page_rgb"]
                ]
                if view != "typed":
                    images.append(case["question_rgb"])
                assert x["id"] == case["id"] and x["images"] == images
                scores[a][view] = grade.rate(x["record"], case, gold["answers"])
        yield root | dict(scores=scores)


def breadth(rows):
    """Apply the unchanged three-arm scorer to overlapping triples. Check overlaps."""
    result = {}
    for omitted in ("shuffle", "answer", "ink"):
        order = [a for a in s.ARMS if a != omitted]
        inverse = dict(zip(c.ARMS, order, strict=True))
        selected = [
            r | dict(scores={k: r["scores"][a] for k, a in inverse.items()})
            for r in rows
        ]
        for title, t in grade.aggregate(selected).items():
            old = result.setdefault(
                title, dict(n=t["n"], families=t["families"], metrics={}, paired={})
            )
            for k, arm in t["metrics"].items():
                a = inverse[k]
                assert old["metrics"].setdefault(a, arm) == arm
            for pair, interval in t["paired"].items():
                methods, sub = pair.split("/", 1)
                key = "-".join(inverse[k] for k in methods.split("-")) + "/" + sub
                assert old["paired"].setdefault(key, interval) == interval
    return result


def boot(matrix, image_ids, draws=DRAWS):
    """Use identical draws in all comparisons. Each sampled image carries all its questions."""
    if not len(image_ids) or matrix.ndim != 2 or len(matrix) != len(image_ids):
        raise ValueError("Expected nonempty, aligned questions")
    ids = {}
    group = np.asarray([ids.setdefault(k, len(ids)) for k in image_ids])
    size = len(ids)
    sums = np.zeros((size, matrix.shape[1]))
    np.add.at(sums, group, matrix)
    counts = np.bincount(group)
    out = np.empty((draws, matrix.shape[1]))
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    for i in range(0, draws, 128):
        length = min(128, draws - i)
        sample = rng.integers(size, size=(length, size))
        multiplicity = np.bincount(
            (sample + np.arange(length)[:, None] * size).ravel(),
            minlength=length * size,
        )
        weights = multiplicity.reshape(length, size).astype(np.float64)
        out[i : i + length] = (weights @ sums) / (weights @ counts)[:, None]
    return size, np.percentile(out, [2.5, 97.5], axis=0)


def summary(rows):
    metrics = {}
    cols = {}
    for a, v in KEYS:
        obs = [r["scores"][a][v] for r in rows]
        x = np.asarray([r["primary"] for r in obs], np.float64)
        cols[a, v] = x
        metrics.setdefault(a, {})[v] = dict(
            mean=float(x.mean()),
            mmf=float(np.mean([r["mmf"] for r in obs])),
            perfect=int((x == 1).sum()),
            nonzero=int((x > 0).sum()),
            stops=Counter(r["stop"] for r in obs),
            changed=sum(
                r["scores"][a]["photograph"]["visible"] != r["scores"][a][v]["visible"]
                for r in rows
            ),
            **{
                k: sum(r[k] for r in obs)
                for k in ("usable", "unreadable", "blank", "decisions", "glyphs")
            },
        )
    matrix = np.stack([cols[a] - cols[b] for a, b in PAIR], axis=1)
    n, limits = boot(matrix, [r["photo"] for r in rows])
    paired = {}
    for k, ((a, v), (b, w)) in enumerate(PAIR):
        key = f"{a}-{b}/{v}" if a != b else f"{a}/{v}-{w}"
        x = matrix[:, k]
        paired[key] = dict(
            mean=float(x.mean()),
            lower=float(limits[0, k]),
            upper=float(limits[1, k]),
            wins=int((x > 0).sum()),
            losses=int((x < 0).sum()),
            ties=int((x == 0).sum()),
        )
    return dict(questions=len(rows), photos=n, metrics=metrics, paired=paired)


def decision(test, old):
    main = {
        f"ink-{a}/photograph": test["paired"][f"ink-{a}/photograph"]["lower"] > 0.0
        for a in s.ARMS[:-1]
    }
    typed = {
        f"ink-{a}/typed": test["paired"][f"ink-{a}/typed"]["lower"] >= -0.01
        for a in ("original", "answer")
    }
    retain = {
        k: old[k]["paired"]["ink-answer/photograph"]["mean"]
        >= (-0.02 if k in grade.PAIRED else -0.01)
        for k in grade.MAIN[:4]
    }
    win = all(main.values()) and all(typed.values())
    return dict(
        main=main,
        typed=typed,
        retained=retain,
        transfer=win,
        eligible=win and all(retain.values()),
    )


def main(seal):
    start = s.begin("result", cuda=False)
    sealed, db = authenticate(seal)
    bound = sealed["bindings"] | c.pins(
        [s.R / "assess.py", grade.CODE, s.path("sealed"), c.E / "result.json"]
    )
    with sources.Transfer(sealed["inputs"]) as data:
        rows = list(photos(data.turns, db[emit.SCENES]))
    old = list(retained(db[emit.RETENTION]))
    assert len(rows) == s.N and len(old) == 1165
    files = {LEDGER.name: c.rows(LEDGER, rows), BREADTH.name: c.rows(BREADTH, old)}
    print("scored", files, flush=True)
    test = summary(rows)
    clean = [r for r in rows if r["clean"]]
    prior = breadth(old)
    earlier = c.read(c.E / "result.json", OLD)
    assert c.read(c.E / "freeze.json", earlier["freeze"])["panel"] == s.CASES
    decision_record = decision(test, prior)
    s.publish(
        "result",
        start,
        bound,
        sealed=seal,
        files=files,
        transfer=test,
        clean=summary(clean) if len(clean) != len(rows) else test,
        retention=prior,
        earlier={k: earlier["metrics"][k]["metrics"] for k in grade.MAIN},
        seed=s.SEED,
        draws=DRAWS,
        decision=decision_record,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
