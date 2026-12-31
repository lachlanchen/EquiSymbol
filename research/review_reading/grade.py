"""Compare training and decision loss separately after authentication."""

from itertools import product
import sys
import numpy as np

from research.customer_questions import grade as prior
from research.visual_reading import reserve as printing
from . import study as s, seal, inference
from .study import c

POLICIES = ("original", "joint", "joint-overlap", "review", "review-overlap")
ORDER = tuple(product(s.VIEWS, POLICIES))
LEDGER = "grades.jsonl.gz"
N = 10000


def bucket(name):
    if name == "original":
        return "joint", "original"
    return name.split("-")[0], "overlap" if name.endswith("-overlap") else "best"


def location(sites, choice, center):
    """Match the nearest typesetter centre to each captured box. Count split
    detections only once in the numerator and each emitted mark in length.
    No box is realigned by reading the answer. Typed input shares exact offsets.
    """
    if not sites:
        return None
    if choice["failure"] or choice["reject"]:
        return 0.0
    if center is None:
        marks = set(range(choice["start"], choice["end"]))
    else:
        b = np.array(choice["boxes"], dtype=float).reshape(-1, 4)
        at = (b[:, :2] + b[:, 2:]) * 0.5
        # Split the calculation to avoid a full page x page distance grid.
        marks = set()
        for x in at:
            d = ((center - x) ** 2).sum(1)
            near = int(d.argmin())
            if d[near] <= 22**2:
                marks.add(near)
    return max(
        2 * sum(i <= x < j for x in marks) / (choice["length"] + j - i)
        for i, j in sites
    )


def answers(pin):
    closed = s.read("seal", pin)
    assert closed["verified"]
    source, docs = seal.closure(closed["joint"], closed["review"], closed["source"])
    rows = list(s.entries(source, s.SOURCE))
    value = {}
    for arm in s.ARMS:
        doc = docs[arm]
        for entry in s.entries(doc, arm + "-answers.jsonl.gz"):
            value[arm, entry["view"], entry["i"]] = entry
    assert len(value) == closed["n"] * 6
    return rows, value, source


def annotate(pin):
    rows, db, source = answers(pin)
    font = printing.Print("en")
    index = 0
    for k in s.DOMAINS:
        for j, r in enumerate(s.raw(k, "test", labels=True)):
            x = rows[index]
            assert (
                x["domain"] == k and x["ordinal"] == j and x["id"] == c.digest(r["id"])
            )
            assert x["query"] == s.previous.address(r["question"]) and x[
                "page"
            ] == s.previous.address(r["context"])
            assert x["title"] == c.digest(k + "\n" + s.norm(r["title"]))
            texts = s.answers(r)
            spans = s.sites(r)
            centers = None
            if spans and x["page_png"]:
                img, pos = font.print(x["page"])
                assert c.digest(printing.encode(img, "clean")) == x["page_png"]
                centers = np.asarray([p.center for p in pos])
            scores = []
            loc = []
            for view, name in ORDER:
                arm, mode = bucket(name)
                rec = db[arm, view, index]
                answer = inference.observed(rec, mode)
                scores.append(prior.score(answer, texts))
                if view != "other":
                    loc.append(
                        location(spans, answer, centers if view == "print" else None)
                    )
            yield dict(
                domain=k,
                group=x["title"],
                i=index,
                id=x["id"],
                answers=len(texts),
                sites=len(spans),
                primary=x["primary"],
                unseen_title=x["unseen_title"],
                unseen_question=x["unseen_question"],
                scores=scores,
                overlap=loc,
            )
            index += 1
    assert index == source["n"]


def bootstrap(measure, keys, n=N):
    blocks = {}
    for i, (domain, cluster) in enumerate(keys):
        row = blocks.setdefault(domain, {}).setdefault(
            cluster, np.zeros(measure.shape[1:])
        )
        row += measure[i]
    gen = np.random.Generator(np.random.PCG64(s.SEED))
    samples = np.zeros((n, *measure.shape[1:]))
    for group in blocks.values():
        values = np.array(list(group.values()))
        num = len(values)
        for lo in range(0, n, 64):
            m = min(n - lo, 64)
            choices = gen.integers(num, size=(m, num))
            freq = np.bincount(
                (choices + num * np.arange(m)[:, None]).ravel(), minlength=m * num
            )
            samples[lo : lo + m] += (
                freq.reshape(m, num) @ values.reshape(num, -1)
            ).reshape(m, *measure.shape[1:])
    return samples


def contrasts(x):
    def get(name, measure="balanced", view="print"):
        return prior.rates(x[..., ORDER.index((view, name)), :])[measure]

    effects = dict(
        adapted_original=get("review") - get("original"),
        adapted_recalibrated=get("review") - get("joint"),
        recalibrated=get("joint") - get("original"),
        overlap=get("review-overlap", "answer_f1") - get("review", "answer_f1"),
        prior_overlap=get("joint-overlap", "answer_f1") - get("joint", "answer_f1"),
    )
    for name in ("review", "review-overlap"):
        effects[name + "_displace"] = get(name, "answer_f1") - get(
            name, "answer_f1", "other"
        )
        effects[name + "_pictures"] = get(name) - get(name, view="type")
        effects[name + "_absolute"] = get(name)
    return effects


def summary(rows):
    agg = dict(n=len(rows), groups=len({r["group"] for r in rows}))
    if not rows:
        return agg
    data = np.asarray([r["scores"] for r in rows]).sum(axis=0)
    addresses = np.array([r["overlap"] for r in rows if r["sites"]])
    agg["cells"] = {
        v: {k: prior.table(data[ORDER.index((v, k))]) for k in POLICIES}
        for v in s.VIEWS
    }
    assert s.VIEWS == ("print", "type", "other")
    agg.update(
        located=len(addresses),
        location={
            v: {
                k: float(addresses[:, ORDER.index((v, k))].mean())
                if len(addresses)
                else None
                for k in POLICIES
            }
            for v in s.VIEWS[:2]
        },
    )
    return agg


def ledger(records):
    groups = {
        "all": records,
        **{
            k: [r for r in records if r[k]]
            for k in ("primary", "unseen_question", "unseen_title")
        },
    }
    primary = groups["primary"]
    groups.update({d: [r for r in primary if r["domain"] == d] for d in s.DOMAINS})
    tables = {k: summary(rows) for k, rows in groups.items()}
    ready = (
        len(primary) >= 200
        and tables["primary"]["groups"] >= 50
        and {bool(r["answers"]) for r in primary} == {False, True}
    )
    if not ready:
        return tables, {}, dict(qualified=False, release=False, choice=None)
    x = np.asarray([d["scores"] for d in primary])
    cases = [(r["domain"], r["group"]) for r in primary]
    draws = bootstrap(x, cases)
    point = contrasts(x.sum(axis=0))
    sample = contrasts(draws)
    assert all(np.isfinite(value).all() for value in sample.values())
    estimates = {
        k: dict(
            point=float(value), interval=np.quantile(sample[k], [0.025, 0.975]).tolist()
        )
        for k, value in point.items()
    }

    def low(k):
        return estimates[k]["interval"][0]

    adapted = min(low("adapted_original"), low("adapted_recalibrated")) > 0
    overlap = low("overlap") > 0
    name = "review-overlap" if overlap else "review"
    j = tables["primary"]["cells"]["print"][name]
    checks = dict(
        adaptation=adapted,
        decline=low(name + "_absolute") > 0.5,
        answers=j["answer_f1"] > 0.35,
        displacement=low(name + "_displace") > 0,
        usable=j["usable"] >= 0.95,
    )
    return (
        tables,
        estimates,
        dict(
            qualified=True,
            checks=checks,
            release=all(checks.values()),
            choice=name,
            overlap=overlap,
        ),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.ROOT / "grade.py",
        s.ROOT / "seal.py",
        s.ROOT / "sources.py",
        s.ROOT / "inference.py",
        s.previous.ROOT / "grade.py",
        "research/turn_memory/census.py",
        "research/visual_reading/reserve.py",
        "research/answer_transfer/printer.py",
        c.check(s.path("seal"), pin),
    )
    rows = list(annotate(pin))
    tables, stats, result = ledger(rows)
    log = c.rows(s.WORK / LEDGER, rows)
    print(len(rows), result, flush=True)
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        order=list(ORDER),
        columns=prior.FIELDS,
        files={LEDGER: log},
        seed=s.SEED,
        draws=N,
        summary=tables,
        estimates=stats,
        decision=result,
    )


if __name__ == "__main__":
    main(sys.argv[1])
