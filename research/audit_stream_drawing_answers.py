"""Recount the complete visual question panel after both answer tapes are sealed."""

from collections import Counter
from hashlib import sha256
import sqlite3
import sys
import unicodedata
from time import perf_counter
import numpy as np
import regex

from radial.stream_shelf import Page
from radial.stream_drawing_book import ROWS, PATH, UNKNOWN
from research import emit_stream_drawing_answers as emission
from research import identify_stream_drawing as reading
from research import stream_drawing_questions as data
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows

REPORT = data.OUT / "result.json"
SAVE = data.OUT / "recount.json"
STORED = data.LOCAL / "score"
WRITERS = ("small", "native")
CODES = ("original", "earlier", "other", "given")
LANGS = ("en", "zh")
MARK = regex.compile(r"\[\s*[gG]\s*[0-9\]#…]")
WORD = regex.compile(r"[\p{Latin}\p{M}]+")
METRICS = (
    "entry",
    "name",
    "tone",
    "language",
    "two",
    "pictures",
    "main",
    "construction",
    "full_statement",
    "ended",
)


def select(labels):
    """Independent ordinal to original, decoded straight from the database."""
    slots = np.fromfile(PATH / ROWS, dtype="<u4")
    assert len(slots) == 12480
    chosen = {int(x) for x in slots if x != UNKNOWN}
    items = {}
    with data.written.reader() as index:
        it = index.db.execute("select name,payload from pages order by name")
        for j, (_, compressed) in enumerate(it):
            if j in chosen:
                p = Page.from_bytes(compressed)
                items[j] = (p.head, sha256(p.text().encode()).hexdigest())
        assert len(items) == len(chosen)
        for v in labels:
            doc = index.lookup(v["head"])
            assert v["record"] == sha256(doc.text().encode()).hexdigest() and doc.group == v["family"]
    return [items.get(int(j), (None, None)) for j in slots]


def words(v):
    return set(WORD.findall(unicodedata.normalize("NFC", v).casefold()))


def literal(response, found, ref, z):
    raw = response["raw"] or ""
    legible = response["valid"]
    stop = response["stop"] == "eos"
    symbols = response["images"]
    yes = legible and bool(words(raw) & words(ref["pronunciation"]))
    who = legible and ref["head"] in raw
    want = [ref["images"][j] for j in ref["order"]]
    if z:
        want.reverse()
    pictures = symbols == want and MARK.search(raw) is None
    spoken = who and yes and stop
    return dict(
        entry=found,
        name=who,
        tone=yes,
        language=spoken,
        two=len(symbols) == 2,
        pictures=pictures,
        main=bool(found and spoken and pictures),
        ended=stop,
    )


def build(ask, states, labels, decoded, table, results):
    mappings = select(labels)
    readings = Counter()
    retained = Counter()
    eligible = set()
    n = len(ask)
    for i, (utterance, row, ref) in enumerate(zip(ask, states, labels, strict=True)):
        original = data.decoded(utterance)
        assert original.digest == row["original"]["source"] and row["earlier"]["binary"] == ref["shape"]
        assert ref["family"] != labels[utterance["donor"]]["family"]
        accept = row["original"]["status"] == "linked"
        if accept:
            eligible.add(i)
        for field in reading.VIEWS:
            r = row[field]
            name, article = mappings[r["match"]["slot"]] if r["match"] is not None else (None, None)
            assert (name, article) == (r["lookup"], r["first"])
            assert (r["head"], r["article"]) == (
                (name, article) if r["status"] == "linked" else (None, None)
            )
        for field in (*reading.VIEWS, "earlier"):
            hit = row[field]["first"] == ref["record"]
            readings[field] += int(hit)
            retained[field] += int(hit and accept)
    for v in readings:
        assert results["reading"][v] == dict(found=readings[v], accepted_correct=retained[v])
    assert results["accepted"] == len(eligible) and results["coverage"] == len(eligible) / n
    assert Counter(z["original"]["status"] for z in states) == results["status"]
    db = sqlite3.connect(":memory:")
    db.execute(
        "create table grades (idx int, lang int, writer text, route text, "
        + ", ".join(name + " int" for name in METRICS)
        + ", primary key(idx,lang,writer,route))"
    )
    votes = load_rows(STORED / "grades.jsonl.gz", results["votes"])
    totals = Counter()
    for v in votes:
        i, z, arm, c = v["index"], v["language"], v["mode"], v["case"]
        assert 0 <= i < n and z in (0, 1) and arm in WRITERS and c in CODES
        j = table[i][c][z]
        assert j == v["receipt"] and v["accepted"] == (i in eligible)
        a = decoded[arm, j] if j is not None else dict(images=[], raw="", valid=False, stop="no_page")
        match = (
            labels[i]["record"]
            if c == "given"
            else (
                states[ask[i]["donor"]]["original"]["first"] if c == "other" else states[i][c]["first"]
            )
        )
        assert (j is None) == (match is None)
        verified = literal(a, match == labels[i]["record"], labels[i], z)
        assert verified.items() <= v["scores"].items() and a["stop"] == v["stop"]
        full = v["scores"]["full_statement"]
        assert not full or verified["main"] and v["scores"]["numbered_statement"]
        totals.update(["requests", a["stop"]])
        totals["copies"] += len(a["images"])

        def put(route, keep):
            args = [i, z, arm, route] + [int(v["scores"][k] and keep) for k in METRICS]
            db.execute("insert into grades values (" + ",".join(["?"] * len(args)) + ")", args)

        put(c, True)
        if c == "original":
            put("selective", v["accepted"])
    assert totals == Counter(results["checks"]) and totals["requests"] == n * 16
    assert db.execute("select count(*) from grades").fetchone() == (n * 20,)
    return db, sorted(eligible)


def verify_interval(x, y, draws, out):
    assert x.shape == y.shape and x.shape[1] == 2
    delta = x.astype(int) - y.astype(int)
    emp = delta.sum(1)
    obs = np.sort(emp[draws].sum(axis=1)) / (2 * len(emp))
    lo = obs[250] * 0.975 + obs[249] * 0.025
    hi = obs[9749] * 0.975 + obs[9750] * 0.025
    assert int(x.sum()) == out["current"] and int(y.sum()) == out["reference"]
    assert int((delta > 0).sum()) == out["gains"] and int((delta < 0).sum()) == out["losses"]
    assert out["delta"] == delta.sum() / delta.size and out["n"] == len(emp)
    assert max(abs(lo - out["interval"][0]), abs(hi - out["interval"][1])) < 1e-12
    return lo > 0


def counts(array, report):
    m = len(array)
    assert m == report["families"] and m * 2 == report["questions"]
    for k, col in enumerate(METRICS):
        x = array[:, :, k]
        assert report[col] == dict(
            en=int(x[:, 0].sum()),
            zh=int(x[:, 1].sum()),
            total=int(x.sum()),
            both=int((x.sum(1) == 2).sum()),
        )


def tables(db, eligible, results, labels):
    n = len(labels)
    assert n == results["families"] == 256
    draws = np.random.default_rng(845003).integers(n, size=(10000, n))
    matrix = {}
    verified = 0
    tests = {}
    for arm in WRITERS:
        score = results["writing"][arm]
        for route in (*CODES, "selective"):
            stmt = (
                "select "
                + ",".join(METRICS)
                + " from grades where writer=? and route=? order by idx,lang"
            )
            block = np.asarray(db.execute(stmt, (arm, route)).fetchall()).reshape(n, 2, len(METRICS))
            matrix[arm, route] = block
            counts(block, score["counts"][route])
        primary = matrix[arm, "original"]
        counts(primary[eligible], score["accepted"])
        groups = ("prior", "partner", "typed", "stratum", "source", "field")
        populations = {
            str(key) + "/" + str(val): [k for k, v in enumerate(labels) if v[key] == val]
            for key in groups
            for val in {row[key] for row in labels}
        }
        assert set(populations) == set(score["subsets"])
        for name, indices in populations.items():
            counts(primary[indices], score["subsets"][name])
        for route, metrics in score["changes"].items():
            for name, estimate in metrics.items():
                index = METRICS.index(name)
                tests[arm, route, name] = verify_interval(
                    primary[:, :, index], matrix[arm, route][:, :, index], draws, estimate
                )
                verified += 1
    k = METRICS.index("main")
    for route, estimate in results["partner_minus_native"].items():
        verify_interval(
            matrix["small", route][:, :, k], matrix["native", route][:, :, k], draws, estimate
        )
        verified += 1
    primary = matrix["native", "original"]
    selected = len(eligible)
    correct = int(primary[eligible, 0, 0].sum())
    complete = int(primary[eligible, :, k].sum())
    assert correct == results["accepted_correct"]
    is_valid = dict(
        sample=n >= 64,
        returned=selected >= 32,
        precision=selected > 0 and correct >= selected * 0.90,
        coverage=selected >= 0.40 * n,
        replies=selected > 0 and complete * 5 >= 8 * selected,
        image=tests["native", "other", "main"],
    )
    assert results["criteria"] == is_valid and all(is_valid.values()) == results["recommend"]
    assert results["improves_on_earlier"] == tests["native", "earlier", "main"]
    return dict(
        intervals=verified,
        eligible=selected,
        correct=correct,
        complete=complete,
        recommend=all(is_valid.values()),
    )


def run(result, freeze):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or SAVE.exists() or not result or sha(REPORT) != result:
        raise ValueError("Need externally bound comparison")
    info = read(REPORT)
    assert info["freeze"] == freeze and all(sha(k) == v for k, v in info["bindings"].items())
    meta, table, jobs, rows = emission.completed(freeze)
    asked, readings = reading.open_readings(meta["readings"])
    assert sha(data.KEY) == read(data.REPORT)["references"]
    labels = read(data.KEY)
    raw = {}
    for x in load_rows(STORED / "physical.jsonl.gz", info["physical"]):
        k = x["arm"], x["id"]
        assert k not in raw and x["stop"] == rows[k[0]][k[1]]["stop"]
        raw[k] = x
    assert len(raw) == 2 * len(jobs)
    db, accepted = build(asked, readings, labels, raw, table, info)
    check = tables(db, accepted, info, labels)
    count = db.execute("select count(*) from grades").fetchone()[0]
    db.close()
    report = dict(
        result=result,
        freeze=freeze,
        source=sha("research/audit_stream_drawing_answers.py"),
        physical=len(raw),
        logical=info["checks"]["requests"],
        including_threshold=count,
        cost=receipt(cg, start),
        **check,
    )
    write(SAVE, report)
    print(sha(SAVE), check, report["cost"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
