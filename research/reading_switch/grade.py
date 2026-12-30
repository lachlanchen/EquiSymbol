"""Match complete predictions to their original readings only after all requests have closed."""

from collections import Counter, defaultdict
import sys
import unicodedata
import numpy as np
from rapidfuzz.distance import Levenshtein
from . import inputs, seal, shift
from . import study as s
from .study import c

CHECKED = (
    "research/stream_camera/grade.py",
    "research/stream_camera/origin.py",
    "research/two_questions/registered.py",
    "research/observed_pages/result.py",
    "research/document_reading/projection.py",
)
METHODS = s.ARMS
BOOT = 10000


def released(pin):
    receipt = s.read("seal", pin)
    d = s.read("emit", receipt["emission"])
    assert d["source"] == receipt["source"] and receipt["confirmed"]
    s.read("source", d["source"])
    items = seal.steps(d)
    calls, blocks = seal.sequence(d, items)
    table = {(x["index"], x["method"]): x for x in calls}
    assert len(table) == 3 * s.N
    docs, _ = inputs.locked(d["source"])
    return receipt, d, docs, table, blocks


def references(rows):
    from research.screen_energy import study as displays, select
    from research.stream_camera import grade as early, origin
    from research.two_questions import reserve as both, registered
    from research.observed_pages import study as op, result
    from research.document_reading import archives, projection as scan, enroll

    original = displays.read("render", s.GP)
    gp = list(
        displays.rows(displays.read("source", original["source"]), select.SOURCES)
    )
    pools = {k: origin.original(k) for k in ("wiki", "reddit")}
    printed = both.sources(both.s.read("source", s.TW))
    tw = {d["id"]: d["targets"] for d in registered.targets(printed)}
    op_gold = {
        str(k): labels
        for k, labels in result.references(op.cases(op.read("reserve", s.OP))).items()
    }
    assert len(op_gold) == s.GROUPS["other"]
    validation = enroll.verify(s.DV)
    doc = []
    for filename, _, pin in archives.entries("validation"):
        for x in scan.open_shard(filename, pin, [*enroll.ASK, "answers"]):
            hold = validation[len(doc)]
            assert all(hold[k] == v for k, v in enroll.profile(x).items())
            doc.append(x["answers"])
    assert len(doc) == len(validation)
    examples = []
    for x in rows:
        i, j = x["part"], x["slot"]
        h = x["family"]
        unit = x["unit"]
        if h == "screens":
            p = gp[i]
            assert p["id"] == x["id"] and p["ordinal"] == i
            example = pools[p["corpus"]][p["document"]]["paragraphs"][p["paragraph"]]
            q = example["qas"][j]
            assert (
                c.digest(early.select.preserve(example["context"])) == p["id"]
                and c.digest(q["id"]) == p["identifiers"][j]
            )
            refs = [a for a, _ in early.targets(p["passage"], q["answers"])]
            unit = str(p["cluster"])
        elif h == "forms":
            assert x["id"] == str(validation[i]["id"])
            refs = doc[i]
        elif h == "printed":
            p = printed[i]
            assert p["id"] == x["id"] and p["questions"][j] == x["question"]
            refs = [p["passage"][u:v] for u, v in tw[p["id"]][j]]
        else:
            assert h == "other"
            refs = op_gold[x["id"]]
        assert isinstance(refs, list) and all(isinstance(y, str) for y in refs)
        examples.append((refs, unit))
    return examples


def normal(text):
    return "".join(unicodedata.normalize("NFKC", text or "").casefold().split())


def credit(item, target):
    r = item["reply"]
    given = normal(r["text"])
    labels = {normal(t) for t in target} - {""}
    valid = bool(r["stop"] in ("complete", "eos") and r["answer"] and given)
    return dict(
        exact=int(valid and given in labels),
        available=int(valid),
        similarity=max(
            (Levenshtein.normalized_similarity(given, y) for y in labels), default=0.0
        )
        if valid
        else 0.0,
        native=int(r["engine"] == "native"),
        stop=r["stop"],
        ns=item["ns"],
    )


def evaluate(docs, refs, by):
    table = []
    for i, (x, (t, topic)) in enumerate(zip(docs, refs, strict=True)):
        table.append(
            dict(
                index=i,
                family=x["family"],
                unit=x["unit"],
                topic=topic,
                group=x["group"],
                references=len(t),
                gold=s.sign(t),
                route=by[i, "switch"]["decision"],
                arms={a: credit(by[i, a], t) for a in METHODS},
            )
        )
    return table


def metrics(rows):
    result = {"count": len(rows), "routes": Counter(x["route"] for x in rows)}
    n = len(rows)
    for arm in METHODS:
        fields = [r["arms"][arm] for r in rows]
        times = np.array([r["ns"] for r in fields], dtype=np.int64)
        result[arm] = dict(
            exact=sum(z["exact"] for z in fields),
            available=sum(z["available"] for z in fields),
            similarity=sum(z["similarity"] for z in fields) / n,
            native=sum(z["native"] for z in fields),
            stops=Counter(z["stop"] for z in fields),
            ns=int(times.sum()),
            ms=np.percentile(times / 1e6, [50, 95]).tolist(),
        )
    for arm in METHODS[:-1]:
        d = Counter(
            r["arms"]["switch"]["exact"] - r["arms"][arm]["exact"] for r in rows
        )
        result[arm].update(gains=d[1], losses=d[-1], delta=(d[1] - d[-1]) / n)
    result["coin_exact"] = (
        result["native"]["exact"] * result["switch"]["native"]
        + result["general"]["exact"] * (n - result["switch"]["native"])
    ) / n
    result["oracle_exact"] = sum(
        max(r["arms"][a]["exact"] for a in METHODS[:-1]) for r in rows
    )
    return result


def paired(table, unit="unit"):
    # Draw all interdependent requests together. Compute each stratum's ratio first.
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    samples = np.zeros((BOOT, 2), dtype=np.float64)
    counts = {}
    for g, n in s.GROUPS.items():
        rows = defaultdict(lambda: [0, 0, 0])
        for r in table:
            if r["family"] != g:
                continue
            z = rows[r[unit]]
            for i, a in enumerate(s.ARMS[:2]):
                z[i] += r["arms"]["switch"]["exact"] - r["arms"][a]["exact"]
            z[2] += 1
        counts[g] = m = len(rows)
        data = np.array(list(rows.values()), dtype=np.int64)
        assert data[:, 2].sum() == n
        for start in range(0, BOOT, 500):
            choices = rng.integers(0, m, size=(500, m))
            block = data[choices].sum(axis=1)
            samples[start : start + 500] += block[:, :2] / block[:, 2:] * n / s.N
    return dict(
        units=counts,
        **{
            arm: np.percentile(samples[:, j], [2.5, 97.5]).tolist()
            for j, arm in enumerate(METHODS[:2])
        },
    )


def collect(rows, d, seal_report, blocks):
    full = metrics(rows)
    group = {k: metrics([r for r in rows if r["family"] == k]) for k in s.GROUPS}
    subsets = {
        k: metrics([r for r in rows if r["group"] == k])
        for k in sorted({r["group"] for r in rows})
    }
    cost = {}
    for a in s.ARMS:
        t = [b for b in blocks if b["method"] == a]
        joules = (
            sum(x["joules"] for x in t)
            if all(x["joules"] is not None for x in t)
            else None
        )
        cost[a] = dict(block_ns=sum(x["elapsed"] for x in t), board_joules=joules)
    limits = paired(rows)
    levels = {}
    for a in METHODS[:2]:
        levels[a] = shift.certificate(
            list(s.GROUPS),
            list(s.GROUPS.values()),
            [x["switch"]["exact"] - x[a]["exact"] for x in group.values()],
        )
    dif = seal_report["differences"]
    sw, g = cost["switch"], cost["general"]
    rule = dict(
        native=limits["native"][0] > 0,
        general=limits["general"][0] > 0,
        share=4 * full["switch"]["native"] >= s.N,
        speed=sw["block_ns"] < g["block_ns"]
        and full["switch"]["ns"] < full["general"]["ns"],
        energy=None not in (sw["board_joules"], g["board_joules"])
        and sw["board_joules"] < g["board_joules"],
        identical=dif["records"] == 0 and dif["cpu_choice"] == 0,
    )
    return dict(
        workloads=group,
        sources=subsets,
        all=full,
        execution=cost,
        weights=d["weights"]["total"]["parameters"],
        draws=BOOT,
        seed=s.SEED,
        primary=limits,
        topics=paired(rows, "topic"),
        sensitivity=levels,
        checks=rule,
        qualified=all(rule.values()),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.ROOT / "grade.py",
        s.ROOT / "shift.py",
        *CHECKED,
        c.check(s.file("seal"), pin),
    )
    hold, d, docs, by, blocks = released(pin)
    refs = references(docs)
    table = evaluate(docs, refs, by)
    rows = c.rows(s.WORK / s.GRADES, table)
    assert table == list(c.consume(s.WORK / s.GRADES, rows))
    s.end("result", t, b, seal=pin, rows=rows, **collect(table, d, hold, blocks))


if __name__ == "__main__":
    main(*sys.argv[1:])
