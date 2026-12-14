"""Verify answer pixels and full offset measures first, then join the held addresses.

Every interval result refers to the original edition of its recipient. The
alternative printings are interventions on ink with an identical ordering.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from radial.stream_print_stability import compare
from research import emit_stream_parallel as run, grade_stream_glance as prior
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

data = run.data
ARMS = run.ARMS
GRADES = data.PUBLIC / "grades.jsonl.gz"
RESULT = data.PUBLIC / "result.json"
SEED = 604127
REPS = 10000
AGAINST = (
    ("together", "shift"),
    ("together", "replay"),
    ("together", "more"),
    ("more", "replay"),
    ("replay", "shift"),
    ("more", "shift"),
    *((k, "pages") for k in ARMS if k != "pages"),
)
FILES = (
    "research/grade_stream_parallel.py",
    "radial/stream_print_stability.py",
    "research/formal/StreamAgreement.lean",
    "evidence/stream-v1/theory/agreement.json",
    *prior.BOUND,
)


def audit(rows, report):
    sums = Counter()
    diff = 0.0
    present = set()
    anchors = {}
    raw = run.DEST
    full = run.STUDIES
    checks = {}
    with ExitStack() as stack:
        z = stack.enter_context(ZipFile(raw / "answers.zip", "r"))
        scores = {k: stack.enter_context((raw / (k + ".logits")).open("rb")) for k in ARMS}
        reread = {k: stack.enter_context((raw / (k + ".logits")).open("rb")) for k in ARMS}
        for j, (r, (s, q, p)) in enumerate(zip(rows, run.requests(), strict=True)):
            assert set(r) == set(s) | {"arms", "scores"} and all(r[k] == s[k] for k in s)
            section, uid, mode = r["section"], r["uid"], r["view"]
            assert len(p) == r["sizes"][1] and len(q) == r["sizes"][0]
            assert len({f.tell() for f in scores.values()}) == 1
            offset = scores[ARMS[0]].tell()
            if (section, mode) in (("extra", "same"), ("development", "original")):
                anchors[section, uid] = (offset, r)
            if section == "altered" or (section == "development" and mode == "alternate"):
                checks[section, uid, mode] = {}
            for k in ARMS:
                current = r["arms"][k]
                assert current["arm"] == k
                n, ties, err = prior.check(z, p, current, scores, r)
                present.add(current["rgba"])
                sums.update(legal=n, tied=int(ties > 1), answers=1)
                diff = max(diff, err)
                if (section, uid, mode) in checks:
                    other, source = anchors["extra" if section == "altered" else section, uid]
                    assert source["sizes"] == r["sizes"] and source["q_pixels"] == r["q_pixels"]
                    pair = []
                    for pointer, result in ((other, source), (offset, r)):
                        reread[k].seek(pointer)
                        b = reread[k].read(4 * 96 * len(p))
                        assert sha256(b).hexdigest() == result["scores"][k]
                        pair.append(np.frombuffer(b, dtype="<f4"))
                    test = compare(*pair)
                    left = source["arms"][k]
                    assert test["same"] == (
                        (left["left"], left["right"]) == (current["left"], current["right"])
                    )
                    checks[section, uid, mode][k] = test
                    sums.update(comparisons=1, certified=int(test["certified"]))
            if j % 500 == 0:
                print("verified", j, sums["answers"], sums["legal"], flush=True)
        assert all(not f.read(1) for f in scores.values())
        assert set(z.namelist()) == present and len(z.namelist()) == len(present) == report["unique"]
    assert len(checks) == full["altered"] + full["development"] // 3
    assert sums["legal"] == report["counts"]["legal"] and sums["answers"] == len(ARMS) * sum(
        full.values()
    )
    return dict(**sums, answer_images=len(present), largest_probability_error=diff), checks


def mixed():
    # The earlier paired collection uses six observations per article:
    # one pair per face, with mixed print at indices 2 and 3.
    old = prior.primary.old
    if sha(old.sources.KEY) != read(old.sources.REPORT)["references"]:
        raise ValueError("Unexpected paired references")
    refs = read(old.sources.KEY)
    faces = old.marks.Face("eval")
    _, joint = run.base.lexicon()
    result = {}
    for entry, r in zip(old.sources.inputs(old.pictures.data.SOURCES), refs, strict=True):
        ix = entry["index"]
        assert ix == r["index"]
        p = entry["context"]
        page = old.marks.paint(joint, faces, entry["key"], "mixed", p)
        for j, items in enumerate(r["labels"]):
            spans = prior.primary.earlier.occurrences(p, items)
            result[6 * ix + 2 + j] = (entry["language"], str(ix), j, spans, page.fingerprint)
    assert len(result) == 1026
    return result


def labels(confirmation):
    inputs = run.train.plan.MATERIAL
    current = data.closed(inputs)
    status = run.screen.status(confirmation["bindings"]["exposure"], inputs)
    dev = {}
    for reference, test, entry in zip(
        load_rows(data.LOCAL / "sites.gz", current["files"]["sites.gz"]),
        status,
        data.rows(current, "development"),
        strict=True,
    ):
        assert test["uid"] == reference["uid"] == entry["uid"]
        assert test["article"] == entry["article"]
        dev[reference["uid"]] = (
            test,
            [(a // 96, a // 96 + a % 96 + 1) for a in reference["sites"]],
            entry["changed"],
        )
    assert len(dev) == current["development"]["questions"]
    extra = run.base.extra
    assert (
        sha(extra.REPORT) == run.base.FRESH and sha(extra.RESPONSE) == read(extra.REPORT)["references"]
    )
    more = read(extra.RESPONSE)
    shaper = prior.Shaper()
    gold = {}
    for row in more:
        page = shaper(row["text"])
        assert list(page.offsets) == row["offsets"] and row["p_pixels"] == page.fingerprint
        spans = set()
        for word, locations in row["answers"].items():
            assert prior.scripts.data.occurrences(page, word) == locations
            spans.update(map(tuple, locations))
        assert spans
        gold[row["index"]] = row, sorted(spans)
    assert len(gold) == 1203
    return mixed(), gold, dev


def entry(r, page, addresses):
    section, uid, v = r["section"], r["uid"], r["view"]
    previous, extra, dev = addresses
    if section == "mixed":
        lang, article, slot, spans, key = previous[uid]
        assert page.fingerprint == key
        return dict(language=lang, article=article, slot=slot), spans
    if section == "development":
        row, spans, changes = dev[uid]
        return dict(language="zh", article=row["article"], slot=0, changed=changes, exposure=row), spans
    item, spans = extra[uid]
    assert item["q_pixels"] == r["q_pixels"]
    if section == "extra":
        assert page.fingerprint == item["p_pixels"]
    else:
        assert v in ("forms", "across") and item["panel"] == "reserve"
    return dict(language=item["language"], article=item["group"], slot=0, panel=item["panel"]), spans


def outcomes(rows, confirmation, checks):
    addresses = labels(confirmation)
    for r, (s, _, p) in zip(rows, run.requests(), strict=True):
        assert all(r[k] == s[k] for k in s)
        attributes, spans = entry(r, p, addresses)
        assert all(0 <= i < j <= len(p) for i, j in spans)
        allowed = {(i, j): p.take(range(i, j)).fingerprint for i, j in spans if j - i <= 96}
        assert allowed
        answers = {}
        for name, ans in r["arms"].items():
            site = (ans["left"], ans["right"])
            yes = site in allowed
            assert p.take(range(*site)).fingerprint == ans["sha256"]
            assert not yes or allowed[site] == ans["sha256"]
            answers[name] = dict(
                exact=yes,
                left=site[0],
                right=site[1],
                collision=not yes and ans["sha256"] in allowed.values(),
                pixels=ans["sha256"],
                score=ans["probability"],
            )
        yield dict(
            **s, **attributes, arms=answers, stability=checks.get((r["section"], r["uid"], r["view"]))
        )


def samples(y, docs, reps=REPS):
    """Question-weighted proportions, sampling articles with all their questions."""
    if not len(y) or len(y) != len(docs):
        raise ValueError("Expected one outcome row per question")
    _, ids = np.unique(np.asarray(docs), return_inverse=True)
    size = ids.max() + 1
    counts = np.bincount(ids)
    data = np.zeros((size, y.shape[1]), dtype=np.int32)
    np.add.at(data, ids, y)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = []
    for i in range(0, reps, 200):
        pick = rng.integers(size, size=(min(reps - i, 200), size))
        draws.append(data[pick].sum(1) / counts[pick].sum(1)[:, None])
    return np.concatenate(draws), data, counts


def difference(v, reps):
    return dict(
        delta=float(np.mean(v)),
        gains=int((v > 0).sum()),
        losses=int((v < 0).sum()),
        interval=np.percentile(reps, [2.5, 97.5]).tolist(),
    )


def summaries(y, docs):
    draws, sums, n = samples(y, docs)
    measures = {
        k: dict(
            hits=int(y[:, i].sum()),
            rate=float(y[:, i].mean()),
            equal_articles=float((sums[:, i] / n).mean()),
        )
        for i, k in enumerate(ARMS)
    }
    compare = {}
    for a, b in AGAINST:
        i, j = ARMS.index(a), ARMS.index(b)
        compare[a + "-" + b] = difference(y[:, i] - y[:, j], draws[:, i] - draws[:, j])
    return dict(count=len(y), articles=len(n), arms=measures, contrasts=compare)


def scores(rows):
    return np.asarray([[int(x["arms"][k]["exact"]) for k in ARMS] for x in rows], dtype=np.int8)


def single(rows, multiple=False):
    if not rows:
        return None
    docs = [x["article"] for x in rows]
    y = scores(rows)
    summary = summaries(y, docs)
    if multiple:
        assert all(t == 2 for t in Counter(docs).values())
        assert all(
            x["slot"] == 0 and z["slot"] == 1 and x["article"] == z["article"]
            for x, z in zip(rows[::2], rows[1::2], strict=True)
        )
        summary["both"] = summaries(y[::2] * y[1::2], docs[::2])
    return summary


def controls(first, second, case):
    if not first:
        return None
    twin = {r["uid"]: r for r in second}
    assert len(twin) == len(second) == len(first) > 0
    aligned = [twin[x["uid"]] for x in first]
    for x, z in zip(first, aligned, strict=True):
        assert x["article"] == z["article"] and x["sizes"] == z["sizes"]
        if case == "erased":
            assert x["p_pixels"] == z["p_pixels"]
        else:
            assert x["q_pixels"] == z["q_pixels"]
    x, y = scores(first), scores(aligned)
    docs = [r["article"] for r in first]
    delta = x - y
    draws, _, _ = samples(delta, docs)
    contrasts = {}
    stability = {}
    for i, k in enumerate(ARMS):
        contrasts[k] = difference(delta[:, i], draws[:, i])
        if case == "erased":
            continue
        values = [v["stability"][k] for v in aligned]
        together = [r["same"] for r in values]
        certified = [r["certified"] for r in values]
        for left, right, same, proved in zip(first, aligned, together, certified, strict=True):
            a, b = left["arms"][k], right["arms"][k]
            assert ((a["left"], a["right"]) == (b["left"], b["right"])) == same
            assert not proved or same
            assert not same or a["exact"] == b["exact"]
        missed = (1 - x[:, i]) * (1 - y[:, i])
        stability[k] = dict(
            same=sum(together),
            changed=len(together) - sum(together),
            certified=sum(certified),
            uncertified_agreement=sum(together) - sum(certified),
            same_wrong=int(missed @ np.asarray(together, dtype="i4")),
            both_wrong=int(missed.sum()),
            certified_wrong=int(missed @ np.asarray(certified, dtype="i4")),
            mean_gap=float(np.mean([r["gap"] for r in values])),
            squared_hellinger=float(np.mean([r["hellinger_squared"] for r in values])),
            median_squared_hellinger=float(np.median([r["hellinger_squared"] for r in values])),
        )
    return dict(
        count=len(first),
        articles=len(set(docs)),
        first_minus_second=contrasts,
        stability=stability,
        both=summaries(x * y, docs),
    )


def analyze(rows):
    collections = defaultdict(list)
    for x in rows:
        section, view, lang = x["section"], x["view"], x["language"]
        first = section + "/" + view + "/" + lang
        collections[first].append(x)
        if section == "extra":
            collections[x["panel"] + "/" + view + "/" + lang].append(x)
        if section == "development":
            for key in ["screened", "article_screened"]:
                if x["exposure"][key]:
                    collections[key + "/" + view + "/zh"].append(x)
    stats = {k: single(v, k.startswith("mixed/")) for k, v in collections.items()}
    control = {}
    for lang, expected, old in [("en", 498, 376), ("zh", 705, 650)]:
        for name, view, n in (("extra", "same", expected), ("mixed", "mixed", old)):
            r = collections[name + "/" + view + "/" + lang]
            assert len(r) == n
            control[name + "/erased/" + lang] = controls(
                r, collections[name + "/erased/" + lang], "erased"
            )
        for v in ["across"] if lang == "en" else ["across", "forms"]:
            same = collections["reserve/same/" + lang]
            changed = collections["altered/" + v + "/" + lang]
            assert len(same) == (124 if lang == "en" else 176)
            control["altered/" + v + "/" + lang] = controls(same, changed, v)
    for name in ("development", "screened", "article_screened"):
        for v in ("alternate", "erased"):
            control[name + "/" + v + "/zh"] = controls(
                collections[name + "/original/zh"], collections[name + "/" + v + "/zh"], v
            )
    assert stats["development/original/zh"]["count"] == 606
    assert control["altered/forms/zh"]["count"] == 176

    def lower(tag, who, both=False):
        table = stats[tag]
        if both:
            table = table["both"]
        return table["contrasts"]["together-" + who]["interval"][0]

    def net(name):
        return control[name]["both"]["contrasts"]["together-more"]["interval"][0]

    def erased(section):
        return control[section]["first_minus_second"]["together"]["interval"][0]

    zh = all(
        lower(tag, who) > 0
        for tag in ("development/original/zh", "extra/same/zh")
        for who in ("shift", "replay")
    )
    en = all(lower(tag, "shift") > -0.03 for tag in ("mixed/mixed/en", "extra/same/en"))
    agreement = all(net(tag) > 0 for tag in ("development/alternate/zh", "altered/forms/zh"))
    quality = {}
    for lang in ("en", "zh"):
        mixed = "mixed/mixed/" + lang
        extra = "extra/same/" + lang
        quality[lang] = dict(
            individual=lower(mixed, "pages") > -0.03,
            both=lower(mixed, "pages", True) > -0.05,
            additional=lower(extra, "pages") > -0.03,
            supplied=erased("mixed/erased/" + lang) > 0,
            conditional=erased("extra/erased/" + lang) > 0,
        )
    return dict(
        views=stats,
        pairs=control,
        outcome=dict(
            chinese=zh,
            english=en,
            joint=zh and en,
            consistency=agreement,
            full_reader=quality,
            comparable=all(all(x.values()) for x in quality.values()),
        ),
    )


def main(pin):
    begin = perf_counter()
    root = cpu()
    if RESULT.exists() or GRADES.exists():
        raise ValueError("Keep previous grades")
    report, rows = run.recorded(pin)
    check, stability = audit(rows, report)
    # No references until the release and every stream have passed this check.
    assert sha(run.FREEZE) == pin
    print("address audit", check, flush=True)
    grades = list(outcomes(rows, report, stability))
    result = analyze(grades)
    assert sha(run.FREEZE) == pin
    ledger = save_rows(GRADES, grades)
    write(
        RESULT,
        dict(
            freeze=pin,
            ledger=ledger,
            verified=check,
            code={k: sha(k) for k in FILES},
            seed=SEED,
            draws=REPS,
            **result,
            cost=receipt(root, begin),
        ),
    )
    print("graded", sha(RESULT), result["outcome"])


if __name__ == "__main__":
    main(*sys.argv[1:])
