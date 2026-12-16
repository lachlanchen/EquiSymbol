"""First-action accuracy and the conditional availability of saved replies."""

import sys
from time import perf_counter

import numpy as np

from research.glyph_law import inputs as src
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from . import corpus as c, fit, emit

NAMES = tuple(fit.SIZES)
DRAWS = 10_000
SEED = 8126551
VISITS = "a46a1d506aa3790f8ef2262ad5745b3c8163ecf7db7cd528c31fc7393eec05d9"
HISTORICAL = "7c1acdbaef8e221488c76960fad7e437569fa06092eabdfc25dabaad8a64e309"
BOOKS = c.PUBLIC.parent.parent / "library"
REFINEMENT = BOOKS / "singles/refinement"
RESULT = c.PUBLIC / "result.json"
ROWS = c.LOCAL / "grades.jsonl.gz"


def details(rows):
    """Use the frozen threshold. An overlength request uses direct writing."""
    if not rows:
        return dict(n=0)
    roles = np.array([r["role"] for r in rows])
    n = np.bincount(roles, minlength=2)
    out = dict(n=len(rows), families=len({r["family"] for r in rows}), roles=n.tolist())
    for key in NAMES:
        z = np.array([r["scores"][key] for r in rows], dtype=np.float64)
        right = (z > 0) == roles
        losses = np.logaddexp(0, z * (1 - 2 * roles))
        hits = np.bincount(roles[right], minlength=2)
        both = all(n > 0)
        out[key] = dict(
            correct=int(right.sum()),
            accuracy=float(right.mean()),
            nats=float(losses.mean()),
            hits=hits.tolist(),
            balanced=float((hits / n).mean()) if both else None,
            balanced_nats=float(0.5 * (losses / n[roles]).sum()) if both else None,
        )
    return out


def group(rows):
    """Columns 0,1 are denominators by role. Subsequent pairs count hits."""
    index = {g: i for i, g in enumerate(sorted({r["family"] for r in rows}))}
    counts = np.zeros((len(index), 2 + 2 * len(NAMES)), dtype=np.int32)
    for r in rows:
        v = counts[index[r["family"]]]
        y = r["role"]
        v[y] += 1
        for k, name in enumerate(NAMES):
            v[2 + 2 * k + y] += int((r["scores"][name] > 0) == y)
    return counts


def opposite(counts):
    v = counts.astype(np.int64)
    ix = v[:, :2].min(1) > 0
    sel = v[ix]
    out = dict(families=int(ix.sum()), questions=int(sel[:, :2].sum()), pairs=int(sel[:, 0] @ sel[:, 1]))
    for j, key in enumerate(NAMES):
        hits = sel[:, 2 + 2 * j : 4 + 2 * j]
        out[key] = dict(both=int(hits[:, 0] @ hits[:, 1]), every=int((hits == sel[:, :2]).all(1).sum()))
    return out


def intervals(counts, draws=DRAWS):
    rng = np.random.Generator(np.random.PCG64(SEED))
    n = len(counts)
    totals = []
    for i in range(0, draws, 64):
        rows = rng.integers(n, size=(min(64, draws - i), n))
        totals.append(counts[rows].sum(axis=1))
    by = np.concatenate(totals)
    assert np.all(by[:, :2] > 0)
    values = (by[:, 2:].reshape(draws, len(NAMES), 2) / by[:, None, :2]).mean(-1)

    def ci(x):
        return np.percentile(x, [2.5, 97.5]).tolist()

    result = {k: ci(values[:, j]) for j, k in enumerate(NAMES)}
    for j, k in enumerate(NAMES[:-1]):
        result["context_minus_" + k] = ci(values[:, -1] - values[:, j])
    return result


def internal(rows):
    allrows = details(rows)
    assert allrows["n"] and min(allrows["roles"]) > 0
    groups = group(rows)
    ci = intervals(groups)
    checks = dict(enough=min(allrows["roles"]) >= 512, balanced=allrows["context"]["balanced"] >= 0.90)
    checks.update({k: ci["context_minus_" + k][0] > 0 for k in NAMES[:-1]})
    return dict(
        metrics=allrows,
        paired=ci,
        opposite=opposite(groups),
        draws=DRAWS,
        seed=SEED,
        gates=checks,
        passed=all(checks.values()),
        tasks={
            t: details([r for r in rows if r["origin"] == t])
            for t in sorted({r["origin"] for r in rows})
        },
    )


def books():
    from research import locate_ilm_library as previously

    _, _, saved = previously.verified(VISITS)
    panel = c.EVIDENCE / "glyph-dialogue/panel.json"
    assert sha(panel) == c.PANEL and sha(REFINEMENT / "result.json") == HISTORICAL
    h = read(REFINEMENT / "result.json")
    assert h["policy"] == "full"
    gold = read(panel)["panel"]
    assert len(gold) == 256
    grades = [
        r
        for r in load_rows(REFINEMENT / "grades.jsonl.gz", h["grades"])
        if r["split"] == "previous" and r["layout"] == "selected"
    ]
    assert len(grades) == len(saved) == 1024
    for i, (s, r) in enumerate(zip(saved, grades, strict=True)):
        assert s["uid"] == str(r["uid"]) == str(i) and r["family"] == i // 4
        assert r["language"] == ("en", "zh")[i % 4 // 2]
        found = s["visit"]["status"] == "found"
        correct = found and s["visit"].get("record") == gold[i // 4]["record"]
        whole = bool(r["grades"]["full"]["main"])
        strict = bool(r["grades"]["full"]["strict"])
        assert not strict or whole
        yield s, dict(language=r["language"], found=found, right=correct, whole=whole, strict=strict)


def integrate(pin):
    f, allrows = emit.frozen(pin)
    archive = read(c.CORPUS)
    fit_rows = list(load_rows(c.ledger("fit"), archive["rows"]["fit"]))
    known = {r["surface"] for r in fit_rows}
    ids = {r["family"] for r in fit_rows}
    check = iter(load_rows(c.ledger("check"), archive["rows"]["check"]))
    prior = books()
    n = 0
    m = 0
    for r in allrows:
        r["duplicate"] = r["surface"] in known
        if r["task"] == "check":
            x = next(check)
            assert r["uid"] == str(n) and x["surface"] == r["surface"]
            assert not r["duplicate"] and x["family"] not in ids
            assert r["scores"] is not None
            r.update(role=x["role"], family=x["family"], origin=x["task"])
            n += 1
        elif r["task"] == "search":
            z, more = next(prior)
            assert r["uid"] == z["uid"] == str(m) and z["length"] == r["width"]
            assert r["surface"] == z["question"] and r["pointer"] == z["reference"]
            r.update(more, role=1)
            m += 1
        else:
            r.update(role=0)
        yield r
    assert (
        m == 1024
        and n == f["counts"]["check"]
        and next(check, None) is None
        and next(prior, None) is None
    )


def rates(rows):
    n = len(rows)
    found = [r for r in rows if r["scores"] is not None]
    out = dict(n=n, in_range=len(found), duplicates=sum(r["duplicate"] for r in rows))
    for k in (*NAMES, "all", "never"):
        if k == "never":
            queries = []
        elif k == "all":
            queries = found
        else:
            queries = [r for r in found if r["scores"][k] > 0]
        v = dict(
            requests=len(queries),
            rate=len(queries) / n if n else None,
            rate_in_range=len(queries) / len(found) if found else None,
        )
        if rows and rows[0]["task"] == "search":
            v.update(
                found=sum(r["found"] for r in queries),
                correct=sum(r["right"] for r in queries),
                whole=sum(r["whole"] and r["right"] for r in queries),
                strict=sum(r["strict"] and r["right"] for r in queries),
            )
        out[k] = v
    return out


def external(rows):
    groups = {}
    for task in emit.TOTAL:
        group = [r for r in rows if r["task"] == task]
        groups[task] = rates(group)
        if task == "search":
            for lang in ("en", "zh"):
                groups["search_" + lang] = rates([r for r in group if r["language"] == lang])
    return groups


def deployment(groups):
    checks = dict(
        full=all(groups[k]["n"] == n for k, n in emit.TOTAL.items()),
        preserved=groups["search"]["context"]["whole"] >= 850,
    )
    for k in ("search_en", "search_zh"):
        v = groups[k]
        checks[k] = v["n"] == 512 and 10 * v["context"]["requests"] >= 9 * v["n"]
    for k in ("numbers", "mgsm", "translations"):
        v = groups[k]
        checks[k] = 50 * v["context"]["requests"] <= v["n"]
    return dict(gates=checks, passed=all(checks.values()))


def main(pin):
    start = perf_counter()
    cap = src.bounds(8, False)
    if RESULT.exists() or ROWS.exists():
        raise FileExistsError("Preserve first grades")
    rows = list(integrate(pin))
    score = internal([r for r in rows if r["task"] == "check"])
    ledger = save_rows(ROWS, rows)
    full = external(rows)
    distinct = external([r for r in rows if not r["duplicate"]])
    policy = deployment(full)
    assert full["search"]["all"]["correct"] == 934 and full["search"]["all"]["whole"] == 871
    usage = src.receipt(cap, start)
    assert usage["seconds"] < 5400 and not usage["swap_bytes"]
    write(
        RESULT,
        dict(
            freeze=pin,
            visits=VISITS,
            correction=HISTORICAL,
            code=sha(__file__),
            ledger=ledger,
            internal=score,
            external=full,
            no_match=distinct,
            deployment=policy,
            usage=usage,
        ),
    )
    print("terminal", sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
