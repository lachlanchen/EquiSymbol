"""Direct conditional probabilities of all pages, with an independent address index."""

from collections import Counter
import sys
import numpy as np

from research.page_search import grade as old, recount as truth
from research.page_centering import grade as baseline
from research.visual_dialogue import common as c, corpus
from research.glyph_concordance import study as copies
from equisymbol.visual_dialogue import reading, prompt
from . import study as s, seal, grade, rank

P = np.longdouble


def background_hashes(model):
    """Re-render the original questions and count observed strings without IDs."""
    saved = iter(c.consume(s.QUERIES, model["questions"]))
    table = Counter()
    totals = Counter()
    vocab = set()
    seen = 0
    for r in corpus.training(model["train"]):
        if r["task"] not in ("reading", "book"):
            continue
        fold = next(saved)
        img = reading.spelled(prompt.drawable(r["question"]))
        q = tuple(bytes.fromhex(g.digest) for g in img.cells)
        assert fold["pair"] == r["pair"] and fold["slot"] == r["slot"]
        assert list(map(bytes.hex, q)) == fold["marks"]
        vocab.update(q)
        for i in range(len(q)):
            for k in range(max(0, i - 4), i + 1):
                table[q[k : i + 1]] += 1
                totals[q[k:i]] += 1
        seen += 1
    assert next(saved, None) is None and seen == model["examples"] == 11264
    assert totals[()] == model["marks"] and len(vocab) == model["alphabet"]
    c.check(s.STATE, model["model"])
    with np.load(s.STATE, allow_pickle=False) as raw:
        keys = [None] + list(map(bytes, raw["alphabet"]))
        assert len(keys) == 1 + len(vocab) and set(keys[1:]) == vocab
        fit = raw["data"]
        assert len(fit) == 1 + len(table)
        for r in fit:
            key = tuple(keys[i] for i in r[:-1] if i)
            if key:
                assert table.pop(key) == int(r[-1])
            else:
                assert int(r[-1]) == totals[()]
        assert not table
    # Use populations of contexts from the independent pass. Every prefix that
    # also terminates a question has an additional occurrence without a successor.
    return vocab, totals


def tally(saved):
    table = Counter()
    for r in c.consume(s.QUERIES, saved):
        marks = tuple(map(bytes.fromhex, r["marks"]))
        for k in range(1, 6):
            table.update(marks[i : i + k] for i in range(len(marks) - k + 1))
    return table


def probabilities(q, context, classes, table, totals):
    dist = []
    for i in range(len(q)):
        p = P(1 + 2 * table[(q[i],)]) / (classes + 2 * totals[()])
        if context:
            for k in range(1, min(4, i) + 1):
                p = (P(table[q[i - k : i + 1]]) + 4 * p) / (totals[q[i - k : i]] + 4)
        assert 0 < p <= 1
        dist.append(p)
    return np.array(dist, dtype=P)


def evidence(q, docs, occ, visual, mode, value, classes, table, totals):
    """Explicitly move probability mass from left to right, without log ratios."""
    kmax = 1 if mode == "single" else 8
    ordinary = probabilities(q, mode != "unigram", classes, table, totals)
    lengths = np.array(list(map(len, docs)))
    count, n = len(q), len(docs)
    idx = value["winner"]
    weight = P(1) / (32 * kmax)
    mass = np.zeros((count + 1, n), dtype=P)
    mass[0, :] = 1
    selected = []
    for i in range(count):
        limit = np.minimum(lengths, min(kmax, count - i))
        single = (1 - limit * weight) * ordinary[i]
        mass[i + 1] += single * mass[i]
        events = []
        for last in range(i + 1, min(i + kmax, count) + 1):
            match = occ.get(q[i:last])
            if match is None:
                break
            for doc, (first, num) in match.items():
                pr = weight * num / (len(docs[doc]) - last + i + 1)
                mass[last, doc] += mass[i, doc] * pr
                if doc == idx:
                    events.append((last, first, num, pr))
        selected.append((single[idx], events))
    assert np.isfinite(mass).all() and (mass[-1] > 0).all()
    loglik = np.log2(mass[-1]) - np.log2(ordinary).sum()
    assert abs(loglik[idx] - value["bits_saved"]) < 1e-8
    if mode != "likelihood":
        order = np.asarray([sum(b > a for b in visual) + 1 for a in visual], dtype=P)
        loglik -= 2 * np.log2(order)
    diff = float(np.max(abs(loglik - np.asarray(value["scores"]))))
    assert diff < 1e-8
    check = int(loglik.argmax())
    gap = float(loglik[check] - loglik[idx])
    assert gap < 1e-8
    assert value["winner"] == value["scores"].index(max(value["scores"]))
    # All unrounded best-address disagreements are retained, including numerical ties.
    suffix = np.ones(count + 1, dtype=P)
    error = P(0)
    trace = {i: (j, k, o, p) for i, j, k, o, p in value["contributions"]}
    for i in reversed(range(count)):
        single, events = selected[i]
        suffix[i] = single * suffix[i + 1] + sum(
            pr * suffix[j] for j, _, _, pr in events
        )
        if not events:
            assert i not in trace
            continue
        marginal = {
            (j, k, o): mass[i, idx] * pr * suffix[j] / mass[count, idx]
            for j, k, o, pr in events
        }
        if i not in trace:
            assert max(marginal.values()) < 1e-300
            continue
        j, k, o, p = trace.pop(i)
        assert docs[idx][k : k + j - i] == q[i:j]
        error = max(error, abs(p - marginal[j, k, o]), abs(p - max(marginal.values())))
    assert not trace and error < 1e-8 and abs(suffix[0] / mass[count, idx] - 1) < 1e-9
    return idx, diff, check != idx, gap, float(error)


def paths(record, rows, earlier):
    assert record["baseline"] == s.PANEL
    keys = rank.items(copies.read("channels", record["channels"]))
    background = s.read("fit", record["fit"])
    vocab, totals = background_hashes(background)
    table = tally(background["questions"])
    wins = {}
    audit = {}
    for lib in s.FAMILIES:
        ids = sorted(i for i, j in rows if j == 0 and rows[i, j]["library"] == lib)
        docs = [keys[i, -1]["keys"] for i in ids]
        occ = {}
        shapes = set(vocab)
        for d, line in enumerate(docs):
            shapes.update(line)
            for j in range(len(line)):
                for k in range(j + 1, min(len(line), j + 8) + 1):
                    where = occ.setdefault(line[j:k], {})
                    a, n = where.get(d, (j, 0))
                    where[d] = (a, n + 1)
        classes = len(shapes) + 1
        assert classes == record["measurements"][lib]["classes"]
        logs = {m: [] for m in rank.MODES}
        for j, i in enumerate(ids):
            for idx in (0, 1):
                k = i, idx
                line = rows[k]
                assert line["index"] == j
                assert line["question"] == keys[k]["packet"]
                old_line = earlier[k]
                query = keys[k]["keys"]
                visual = old_line["adjusted"]["scores"]
                wins[k] = {}
                for mode, item in line["votes"].items():
                    ix, *dif = evidence(
                        query, docs, occ, visual, mode, item, classes, table, totals
                    )
                    wins[k][mode] = ix
                    logs[mode].append(dif)
                wins[k].update(
                    adjusted=old_line["adjusted"]["winner"],
                    raw=old_line["raw"]["winner"],
                )
        audit[lib] = {}
        for m, v in logs.items():
            dif, changed, gap, err = np.array(v).T
            audit[lib][m] = dict(
                max_abs=float(max(dif)),
                near_tie_index_changes=int(changed.sum()),
                maximum_displacement_bits=float(max(gap)),
                posterior_error=float(max(err)),
                checked=len(v),
            )
        print(lib, len(ids), len(occ), audit[lib]["hybrid"], flush=True)
        del occ
    return wins, audit


def stats(result, groups):
    rep = result["libraries"]
    rng = np.random.default_rng(1261228)
    passed = {}
    matrices = {}
    for lib in (*s.FAMILIES, "pooled"):
        rows = groups[lib]
        assert len(rows) == 2 * rep[lib]["pages"]
        for metric in rows[0]:
            totals = np.array([int(x[metric]) for x in rows])
            assert totals.sum() == rep[lib]["measured"][metric]["requests"]
            both = totals[::2] * totals[1::2]
            assert both.sum() == rep[lib]["measured"][metric]["pairs"]
        if lib != "pooled":
            n = len(rows) // 2
            matrices[lib] = rng.integers(n, size=(10000, n))
        for name, delta in rep[lib]["changes"].items():
            x, y = name.split("-")

            def differences(v):
                z = groups[v]
                return np.array(
                    [
                        int(a[x] and b[x]) - int(a[y] and b[y])
                        for a, b in zip(z[::2], z[1::2], strict=True)
                    ]
                )

            selected = s.FAMILIES if lib == "pooled" else (lib,)
            draws = sum(differences(v)[matrices[v]].sum(1) for v in selected)
            z = differences(lib)
            ci = np.percentile(draws / len(z), [2.5, 97.5])
            assert np.array_equal(ci, [delta["lower"], delta["upper"]])
            assert (
                z.mean() == delta["delta"]
                and sum(z > 0) == delta["gains"]
                and sum(z < 0) == delta["losses"]
            )
            passed[lib, name] = (ci[0] > 0, z.sum() * 20 >= -len(z))

    def affirmative(name):
        return passed["pooled", name][0]

    retrieval = affirmative("hybrid-adjusted")
    written = affirmative("joint-previous")
    retain = all(passed[lib, "joint-previous"][1] for lib in s.FAMILIES)
    context = affirmative("hybrid-unigram")
    half = all(
        rep[k]["measured"]["given"]["pairs"] <= 2 * rep[k]["measured"]["joint"]["pairs"]
        for k in s.FAMILIES
    )
    assert (
        retrieval,
        written,
        retain,
        context,
        half,
        retrieval and written and retain and half,
    ) == tuple(
        result[k]
        for k in (
            "search_pass",
            "writing_pass",
            "retained",
            "context",
            "half",
            "recommend",
        )
    )
    return len(passed)


def main(pin):
    t = s.begin("recount")
    result = s.read("result", pin)
    closure = s.read("sealed", result["sealed"])
    run = s.read("write", closure["write"])
    rank = s.read("rank", run["rank"])
    ranks, answers = seal.replay(run)
    earlier, original = grade.old_records()
    _, first = baseline.old_records(s.centered.VERIFIED)
    choices, audit = paths(rank, ranks, earlier)
    given = old.prior()
    targets = old.references()
    catalog = list(c.consume(s.GRADES, result["ledger"]))
    groups = {k: [] for k in (*s.FAMILIES, "pooled")}
    popularity = Counter()
    for i, r in enumerate(catalog):
        key = divmod(i, 2)
        entry, rec = answers[key]
        lib = entry["library"]
        j = entry["original"]
        gold = targets[j][1]["answers"]
        assert (r["pair"], r["slot"]) == key and r["winners"] == choices[key]
        z = {k: v == ranks[key]["index"] for k, v in choices[key].items()}
        z.update(
            before=truth.expected(original[key][1], gold, lib),
            written=truth.expected(rec, gold, lib),
            given=truth.expected(given[j], gold, lib),
        )
        z["previous"] = z["before"] and z["adjusted"]
        z["raw_joint"] = z["raw"] and truth.expected(first[key][1], gold, lib)
        z["joint"] = z["written"] and z["hybrid"]
        z["matched"] = z["hybrid"] and (z["before"] if r["same"] else z["written"])
        assert all(r[k] == v for k, v in z.items())
        assert r["same"] == (original[key][1]["input"] == rec["input"])
        for cat in (lib, "pooled"):
            groups[cat].append(z)
            for k, v in choices[key].items():
                popularity[cat, k, lib, v] += 1
    for lib in groups:
        for k in ("raw", "adjusted", "single", "likelihood", "unigram", "hybrid"):
            hist = [
                n
                for (category, col, _, _), n in popularity.items()
                if category == lib and col == k
            ]
            assert max(hist) == result["libraries"][lib]["measured"][k]["maximum"]
    n = stats(result, groups)
    assert n == 32 and len(catalog) == 640
    b = result["bindings"] | s.bind(
        s.path("result"), s.R / "recount.py", s.base.R / "recount.py"
    )
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        verification=audit,
        cases=len(catalog),
        paths=len(choices),
        intervals=n,
        score_vectors=len(choices) * 4,
        passed=True,
        recommend=result["recommend"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
