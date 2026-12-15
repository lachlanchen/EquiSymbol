"""Paired comparisons on recorded visual answers. Draw articles, keeping all seeds together."""

from collections import defaultdict
import sys
from time import perf_counter
from research import check_ilm_mentor as check, grade_stream_parallel as old
from research.grade_ilm_prediction import assess, groups, matrix
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

run = check.run
PREVIOUS = "5ffa6541bc8c08e08393e7d6b8cb01a3d75e830cc8f667c5f7f03b9bc5a536d8"
RESULT = run.fit.PUB / "result.json"
LEDGER = run.fit.PRIVATE / "outcomes.gz"
MAIN = "hidden"
MODES = run.fit.MODES
SEEDS = run.fit.SEEDS
BOOT = 604211
DRAWS = 10000
EN = "extra/same/en"
ZH = "extra/same/zh"
DR = "development/original/zh"
DR_BOTH = "development/alternate/zh"
FORMS = "altered/forms/zh"
BIND = ("research/grade_ilm_mentor.py", "research/grade_ilm_prediction.py", *old.FILES)


def contrasts():
    return [(MAIN, k) for k in MODES if k != MAIN]


def panel(rows, reps):
    values = {m: matrix(rows, m) for m in MODES}
    return assess([r["article"] for r in rows], values, contrasts(), reps)


def pair(first, other, reps):
    if not first or len(first) != len(other):
        raise ValueError("Missing original or counterpart")
    matches = {r["uid"]: r for r in other}
    if len(matches) != len(first):
        raise ValueError("Duplicated counterpart")
    refs = [matches[r["uid"]] for r in first]
    assert all(
        (r["article"], r["sizes"]) == (x["article"], x["sizes"])
        and (r["p_pixels"] == x["p_pixels"] if x["view"] == "erased" else r["q_pixels"] == x["q_pixels"])
        for r, x in zip(first, refs, strict=True)
    )
    observations = {}
    tests = []
    for m in MODES:
        a, b = matrix(first, m), matrix(refs, m)
        stable = (matrix(first, m, "left") == matrix(refs, m, "left")) & (
            matrix(first, m, "right") == matrix(refs, m, "right")
        )
        observations.update(
            {
                m: a & b,
                m + ".intact": a,
                m + ".changed": b,
                m + ".unchanged": stable,
                m + ".stable_error": stable & ~a & ~b,
                m + ".recovered": ~a & b,
                m + ".lost": a & ~b,
            }
        )
        tests.append((m + ".intact", m + ".changed"))
    return assess([r["article"] for r in first], observations, tests + contrasts(), reps)


def comparison(rows, reps=DRAWS):
    b = groups(rows)
    table = {k: panel(r, reps) for k, r in b.items()}
    pairs = {}

    def link(prefix, name, lang, changed, prefix2=None):
        key = "/".join((prefix2 or prefix, changed, lang))
        pairs[key] = pair(b["/".join((prefix, name, lang))], b[key], reps)

    for lang in ["en", "zh"]:
        link("extra", "same", lang, "erased")
        link("mixed", "mixed", lang, "erased")
        link("reserve", "same", lang, "across", "altered")
    link("reserve", "same", "zh", "forms", "altered")
    for group in ["development", "screened", "article_screened"]:
        for view in ["alternate", "erased"]:
            link(group, "original", "zh", view)
    for field, total in ((EN, 498), (ZH, 705), (DR, 606), ("mixed/mixed/en", 376), (FORMS, 176)):
        assert table[field]["n"] == total
    return table, pairs


def simultaneous(rows, reps=DRAWS):
    result = {}
    for lang in ("en", "zh"):
        index = defaultdict(dict)
        for r in rows:
            if r["section"] == "mixed" and r["view"] == "mixed" and r["language"] == lang:
                k = r["article"]
                assert r["slot"] not in index[k]
                index[k][r["slot"]] = r
        a, b = ([pair[i] for pair in index.values()] for i in [0, 1])
        assert len(a) == len(b) == ({"en": 188, "zh": 325}[lang])
        assert all(
            u["p_pixels"] == r["p_pixels"] and u["q_pixels"] != r["q_pixels"]
            for u, r in zip(a, b, strict=True)
        )
        values = {}
        for name in MODES:
            first, second = matrix(a, name), matrix(b, name)
            fixed = (matrix(a, name, "left") == matrix(b, name, "left")) & (
                matrix(a, name, "right") == matrix(b, name, "right")
            )
            values.update(
                {name: first & second, name + ".same": fixed, name + ".neither": ~first & ~second}
            )
        result[lang] = assess(list(index), values, contrasts(), reps)
    return result


def criteria(basic, paired, both):
    def beat(k, other="detached", minimum=0.0):
        return basic[k]["tests"][MAIN + "-" + other]["ci"][0] > minimum

    mixed = "mixed/mixed/zh"
    gain = {a + "-" + k: beat(k, a) for a in ("detached", "moved") for k in (ZH, mixed)}
    keep = {k: beat(k, minimum=-0.03) for k in (EN, "mixed/mixed/en", DR)}
    keep["both"] = both["zh"]["tests"]["hidden-detached"]["ci"][0] > -0.01
    erase = {
        k: paired[k + "/erased/zh"]["tests"]["hidden.intact-hidden.changed"]["ci"][0] > 0
        for k in ("extra", "mixed")
    }
    visibility = {k: beat(k, "visible") for k in (ZH, mixed)}
    ok = all((*gain.values(), *keep.values(), *erase.values()))
    return dict(
        chinese=gain,
        retained=keep,
        erasure=erase,
        visibility=visibility,
        passed=ok,
        hiding=ok and all(visibility.values()),
    )


def parent_check(rows):
    assert sha(old.RESULT) == PREVIOUS
    d = read(old.RESULT)
    assert d["freeze"] == run.SOURCE
    checks = defaultdict(int)
    for current, parent in zip(rows, load_rows(old.GRADES, d["ledger"]), strict=True):
        assert all(
            current[k] == parent[k]
            for k in ("section", "uid", "view", "language", "article", "q_pixels", "p_pixels", "sizes")
        )
        control = current["arms"]["detached-604107"]
        older = parent["arms"]["together"]
        for field in ("exact", "left", "right", "pixels"):
            checks[field] += int(control[field] == older[field])
        checks["n"] += 1
    return checks


def main(pin, auth):
    start = perf_counter()
    c = cpu()
    if not __debug__ or RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    code = {k: sha(k) for k in BIND}
    report, items = check.validate(pin, auth)
    assert sha(run.prior.FREEZE) == run.SOURCE
    data = list(old.outcomes(items, read(run.prior.FREEZE), {}))
    assert len(data) == report["requests"] == 6752
    replay = parent_check(data)
    panels, pairs = comparison(data)
    both = simultaneous(data)
    decision = criteria(panels, pairs, both)
    assert code == {k: sha(k) for k in BIND} and sha(run.FINAL) == pin
    ledger = save_rows(LEDGER, data)
    assert list(load_rows(LEDGER, ledger)) == data
    out = dict(
        predictions=pin,
        verified=auth,
        old=PREVIOUS,
        replay=replay,
        ledger=ledger,
        n=len(data),
        seed=BOOT,
        draws=DRAWS,
        seeds=list(SEEDS),
        code=code,
        decision=decision,
        single=panels,
        both=both,
        paired=pairs,
        cost=receipt(c, start),
    )
    write(RESULT, out)
    print(sha(RESULT), decision, replay, out["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
