"""Score the closed paired-print experiment. Keep all per-request records private."""

from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from research import paired_ink_audit as audit, grade_stream_parallel as prior
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows

collect = audit.collection
source = collect.source
METHODS = audit.MODELS
RESULT = source.PUBLIC / "result.json"
SCORED = source.PRIVATE / "scores.gz"
SEED = 604208
N = 10000
FOCUS = "centre"


def verified(freeze, check):
    if not __debug__ or not freeze or not check or sha(audit.CHECK) != check:
        raise ValueError("Supply both external pins")
    doc, rows = collect.restore(freeze)
    old = read(audit.CHECK)
    assert old["source"] == source.PRIOR and old["freeze"] == freeze
    assert old["program"] == sha(Path(audit.__file__))
    assert old["results"]["anchors"] == 1203 + 476 + 606 * 2
    assert old["results"]["verified"] == source.TOTAL * len(METHODS)
    assert len(rows) == source.TOTAL
    return doc, rows


def enroll(doc, rows):
    # Only the preceding, joint closure permits this call.
    _, gold, dev = prior.labels(read(source.old.FREEZE))
    coverage = defaultdict(set)
    for r, (meta, q, p) in zip(rows, source.reopen(doc["inputs"]["sources"]), strict=True):
        assert all(r[k] == v for k, v in meta.items())
        assert r["p"] == p.fingerprint and r["q"] == q.fingerprint
        uid, v = r["uid"], r["view"]
        if r["corpus"] == "mlqa":
            item, spans = gold[uid]
            assert item["group"] == r["article"] and item["language"] == r["language"]
            assert item["panel"] == r["panel"] and item["q_pixels"] == r["q"]
            if v == "same":
                assert item["p_pixels"] == r["p"]
            flags = {}
        else:
            test, spans, changes = dev[uid]
            assert r["corpus"] == "drcd" and r["language"] == "zh" and test["article"] == r["article"]
            flags = {k: test[k] for k in ("screened", "article_screened")}
        assert all(0 <= a < b <= len(p) for a, b in spans)
        allowed = {(a, b): p.take(range(a, b)).fingerprint for a, b in spans if b - a <= 96}
        assert allowed and tuple(r["returns"]) == METHODS
        scores = {}
        for k, a in r["returns"].items():
            site = a["left"], a["right"]
            ink = p.take(range(*site)).fingerprint
            assert ink == a["ink"]
            assert site not in allowed or allowed[site] == ink
            scores[k] = dict(
                exact=site in allowed,
                site=site,
                ink=ink,
                picture=a["image"],
                collision=site not in allowed and ink in allowed.values(),
            )
        key = (r["corpus"], uid)
        assert v not in coverage[key]
        coverage[key].add(v)
        yield dict(
            **meta, flags=flags, links=len(r["links"]), allowed=[list(i) for i in allowed], scores=scores
        )
    assert len(coverage) == len(gold) + len(dev) == 1809


def draw(hits, articles, reps=N):
    # Questions are weighted equally. A resampling unit contains every question in one article.
    idx = {k: i for i, k in enumerate(sorted(set(articles)))}
    groups = np.zeros((len(idx), hits.shape[1] + 1), np.int64)
    for d, y in zip(articles, hits, strict=True):
        groups[idx[d], :-1] += y
        groups[idx[d], -1] += 1
    rng = np.random.Generator(np.random.PCG64(SEED))
    for j in range(0, reps, 200):
        sub = rng.integers(len(groups), size=(min(200, reps - j), len(groups)))
        sums = groups[sub].sum(1)
        yield sums[:, :-1] / sums[:, [-1]]


def describe(rows, partner=None, reps=N, examples=None):
    # Joint exact allows two different accepted sites if both render correct intervals.
    docs = [r["article"] for r in rows]
    n = len(rows)
    if partner is not None:
        assert len(partner) == n
        for a, b in zip(rows, partner, strict=True):
            assert all(a[k] == b[k] for k in ("uid", "corpus", "language", "article", "allowed", "q"))

    def exact(i, k):
        return rows[i]["scores"][k]["exact"] and (partner is None or partner[i]["scores"][k]["exact"])

    y = np.array([[exact(i, k) for k in METHODS] for i in range(n)], dtype=np.int64)
    piv = METHODS.index(FOCUS)
    boots = np.concatenate(list(draw(y, docs, reps)))
    outcome = {}
    for j, k in enumerate(METHODS):
        points = boots[:, piv] - boots[:, j]
        changes = y[:, piv] - y[:, j]

        def different(field):
            return sum(
                any(
                    t[i]["scores"][k][field] != t[i]["scores"][FOCUS][field]
                    for t in ([rows, partner] if partner is not None else [rows])
                )
                for i in range(n)
            )

        gains = int((changes > 0).sum())
        losses = int((changes < 0).sum())
        entry = dict(
            exact=int(y[:, j].sum()),
            gains=gains,
            losses=losses,
            centre_delta=float(changes.mean()),
            interval=np.percentile(points, [2.5, 97.5]).tolist(),
            address_differences=different("site"),
            ink_differences=different("ink"),
            png_differences=different("picture"),
        )
        assert entry["png_differences"] == entry["ink_differences"] <= entry["address_differences"]
        if partner is None:
            entry["same_picture_other_site"] = sum(r["scores"][k]["collision"] for r in rows)
        else:
            entry["same_address"] = sum(
                a["scores"][k]["site"] == b["scores"][k]["site"]
                for a, b in zip(rows, partner, strict=True)
            )
            entry["same_correct_address"] = sum(
                y[i, j].item() and a["scores"][k]["site"] == b["scores"][k]["site"]
                for i, (a, b) in enumerate(zip(rows, partner, strict=True))
            )
        if examples is not None and k != FOCUS:
            examples[k] = {
                name: next((int(rows[i]["ordinal"]) for i, z in enumerate(changes) if z == hit), None)
                for name, hit in (("gain", 1), ("loss", -1))
            }
        outcome[k] = entry
    return dict(
        n=n,
        articles=len(set(docs)),
        links=sum(r["links"] for r in rows),
        none=sum(r["links"] == 0 for r in rows),
        arms=outcome,
    )


def analysis(rows, reps=N):
    panels = {}
    first = {}
    for lang, tot, res in (("en", 498, 124), ("zh", 705, 176)):
        for section, n in (("current", tot - res), ("reserve", res), ("all", tot)):
            which = [
                r
                for r in rows
                if r["language"] == lang
                and r["corpus"] == "mlqa"
                and (section == "all" or r["panel"] == section)
            ]
            original = [r for r in which if r["view"] == "same"]
            assert len(original) == n
            name = f"{lang}/{section}/"
            panels[name + "same"] = describe(original, reps=reps)
            for v in source.prints.views(lang):
                if v == "same":
                    continue
                altered = [r for r in which if r["view"] == v]
                assert len(altered) == n
                panels[name + v] = describe(altered, reps=reps, examples=first.setdefault(name + v, {}))
                panels[name + "both-" + v] = describe(altered, original, reps)
    for section, n in (("development", 606), ("screened", 208), ("article_screened", 144)):
        which = [
            r
            for r in rows
            if r["corpus"] == "drcd" and (section == "development" or r["flags"][section])
        ]
        original = [r for r in which if r["view"] == "original"]
        changed = [r for r in which if r["view"] == "alternate"]
        assert len(original) == len(changed) == n
        name = f"drcd/{section}/"
        panels[name + "original"] = describe(original, reps=reps)
        panels[name + "alternate"] = describe(
            changed, reps=reps, examples=first.setdefault(name + "alternate", {})
        )
        panels[name + "both"] = describe(changed, original, reps)
    checks = {}
    for lang in ("en", "zh"):
        for v, k, limit in [("across", k, 0) for k in ("links", "raw", "rotated")] + [
            ("same", "raw", -0.01)
        ]:
            tag = f"{lang}/current/{v}"
            value = panels[tag]["arms"][k]["interval"][0]
            checks[tag + "/" + k] = bool(value > limit)
    return panels, checks, first


def main(freeze, check):
    t = perf_counter()
    cg = cpu()
    if RESULT.exists() or SCORED.exists():
        raise FileExistsError("Preserve the existing score")
    doc, rows = verified(freeze, check)
    key = save_rows(SCORED, enroll(doc, rows))
    joined = list(load_rows(SCORED, key))
    panels, checks, first = analysis(joined)
    sample = source.PRIVATE / "examples.json"
    examples = {
        i
        for group in first.values()
        for entry in group.values()
        for i in entry.values()
        if i is not None
    }
    write(sample, dict(first=first, rows=[j for j in joined if j["ordinal"] in examples]))
    write(
        RESULT,
        dict(
            program=sha(Path(__file__)),
            label_reader=sha(Path(prior.__file__)),
            freeze=freeze,
            audit=check,
            observations=key,
            examples=sha(sample),
            seed=SEED,
            reps=N,
            checks=checks,
            passed=all(checks.values()),
            panels=panels,
            cost=receipt(cg, t),
        ),
    )
    print(sha(RESULT), checks)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("need: freeze_sha256 audit_sha256")
    main(*sys.argv[1:])
