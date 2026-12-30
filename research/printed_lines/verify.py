"""Recount image assignments, evidence coverage and answers from the sealed archives."""

from collections import Counter, defaultdict
from functools import lru_cache
import math
from hashlib import sha256
import json
import sys

import numpy as np
import orjson

from research.paper_on_desk import verify as v, study as ps
from research.scientific_reading import papers
from equisymbol import line_alphabet as alphabet
from . import grade as g, study as s
from .study import c


def locate(planes):
    # Keep all offsets in a multimap, including repeats on other pages.
    table = defaultdict(list)
    for p in planes:
        txt = p["normalized"]
        for pos in range(len(txt) - 11):
            table[txt[pos : pos + 12]].append((p["number"], pos))

    @lru_cache(maxsize=4096)
    def addresses(value):
        text = v.normalized(value)
        if len(text) < 20:
            return "short", None, 0, []
        at = defaultdict(list)
        for i in range(len(text) - 11):
            at[text[i : i + 12]].append(i)
        hits = defaultdict(list)
        for k, occ in at.items():
            if len(occ) != 1 or len(table.get(k, ())) != 1:
                continue
            page, j = table[k][0]
            # Each interval votes for a constant address offset at its target positions.
            hits[page].append((occ[0], j - occ[0]))
        d = {}
        for page, starts in hits.items():
            entries = [set() for _ in text]
            for i, delta in starts:
                for options in entries[i : i + 12]:
                    options.add(delta)
            count = sum(bool(opts) for opts in entries)
            if count >= max(20, (len(text) * 13 + 19) // 20):
                d[page] = (entries, count)
        if len(d) != 1:
            return ("absent" if not d else "ambiguous"), None, 0, []
        page = next(iter(d))
        entries, count = d[page]
        target = planes[page - 1]["centers"]
        valid = [
            target[i + next(iter(q))] for i, q in enumerate(entries) if len(q) == 1
        ]
        coords = [x for x in valid if x is not None]
        status = (
            "located"
            if len(coords) >= max(18, (3 * len(text) + 4) // 5)
            else "coordinates"
        )
        return status, page, count, coords

    return addresses


def anchors(raw, obs, locate_page, regions):
    assert c.digest(raw) == obs["phrase"]
    if raw.startswith("FLOAT SELECTED"):
        assert obs["status"] == "figure"
        return [], []
    status, page, count, points = locate_page(raw)
    assert obs["status"] == status and obs["length"] == len(v.normalized(raw))
    if page is not None:
        assert (obs["page"], obs["coverage"], obs["mapped"]) == (
            page,
            count,
            len(points),
        )
        assert sha256(orjson.dumps(points)).hexdigest() == obs["position_digest"]
    if status != "located":
        return [], []
    xy = np.array(points)
    choices = []
    for r in regions:
        if r["error"] or r["page"] != page:
            continue
        xy0 = np.array(r["rectangle"]) * 1024
        ok = ((xy >= xy0[:2]) & (xy < xy0[2:])).all(1)
        if int(ok.sum()) >= (len(xy) + 1) // 2:
            choices.append(r["field"])
    return [page], choices


def recount(row, method, record, qs, truth, mode, positions, locator, tally):
    j = row["number"]
    score = row["methods"][mode]
    ind = score["answers"][method]
    assert c.digest(truth["question_id"]) == qs[j]["key"] == row["question"]
    sources = []
    for ans, obs in zip(truth["answers"], ind, strict=True):
        page = set()
        field = set()
        for text, annotation in zip(
            filter(bool, ans["answer"]["evidence"]), obs["audit"], strict=True
        ):
            if mode == "strict":
                p0, f0 = v.verify_map(text, annotation, positions, record["regions"])
            else:
                p0, f0 = anchors(text, annotation, locator, record["regions"])
            assert f0 == annotation["sites"]
            page.update(p0)
            field.update(f0)
            tally[mode + "_checks"] += 1
        assert sorted(field) == obs["sites"] and sorted(page) == obs["pages"]
        sources.append((v.answer(ans["answer"]), page, field))
    assert any(pages for _, pages, _ in sources) == score["mapped"]
    cyclic = (*range(j + 1, len(qs)), *range(j))
    donor = next(
        (
            i
            for i in cyclic
            if papers.clean(qs[i]["body"]) != papers.clean(qs[j]["body"])
        ),
        None,
    )
    assert donor == score["donor"]
    for suffix in ("", "/bm25", "/displaced"):
        key = method + suffix
        i = donor if suffix == "/displaced" else j
        if i is None:
            assert key not in score["methods"]
            continue
        stats = score["methods"][key]
        question = record["requests"][i] if record["requests"] else {}
        trial = question.get("arms", {}).get(
            "bm25" if suffix == "/bm25" else "match", {}
        )
        candidate = sorted(
            trial.get("order", ()), key=lambda v: (-v["score"], v["location"])
        )
        order = [k["location"] for k in candidate]
        visited = tuple(dict.fromkeys(record["regions"][k]["page"] for k in order))
        for upto in (1, 5):
            assert (
                int(any(set(order[:upto]) & a[2] for a in sources))
                == stats[f"hit{upto}"]
            )
            assert (
                int(any(set(visited[:upto]) & a[1] for a in sources))
                == stats[f"page{upto}"]
            )
        if suffix == "/displaced":
            continue
        ans = trial.get("packet", {}).get("reply")
        answer = ans["proposed"]["text"] if ans else ""
        assert bool(answer and answer.strip()) == stats["valid"]
        for prefix in ("", "joint_"):
            vals = [
                v.agree(answer, answer0)
                for answer0, pages, fields in sources
                if not prefix or (order and order[0] in fields)
            ]
            for k, metric in enumerate(("exact", "f1")):
                assert stats[prefix + metric] == max(
                    (pair[k] for pair in vals), default=0
                )
        tally["answer_scores"] += 1


def letter(c):
    return c.lower() if ("0" <= c <= "9" or "A" <= c <= "Z" or "a" <= c <= "z") else ""


def check_rows(item, docs, archive, planes, tally):
    names = " " + json.loads(open(g.BASIS, "rb").read())["alphabet"]
    types = sorted(alphabet.glyphs(), key=lambda r: r[1] != " ")
    by_code = "".join(t[1] for t in types)
    points = {
        p["number"]: [
            (z[0] / 1024, z[1] / 1024, i, letter(ch))
            for i, (ch, z) in enumerate(zip(p["normalized"], p["centers"], strict=True))
            if z and letter(ch)
        ]
        for p in planes
    }
    candidates = next(
        (docs[m]["regions"] for m in ("lines", "predict") if docs[m]["regions"]), []
    )
    actual = []
    for reg in candidates:
        a, b = reg["rectangle"][:2]
        for row in reg["rows"]:
            x, y, r, d = row["box"]
            in_rect = [
                (i, k, j, ch)
                for i, j, k, ch in points[reg["page"]]
                if 0 <= i - a - x < r - x and 0 <= j - b - y < d - y
            ]
            if len(in_rect) < 20 or len({v[0] for v in in_rect}) < 15:
                continue
            lo, hi = np.percentile([v[2] for v in in_rect], [5, 95])
            if 2 * (hi - lo) > d - y:
                continue
            actual.append(
                (
                    (reg["field"], row["number"], row["box"]),
                    "".join(c[3] for c in sorted(in_rect)),
                )
            )
            if len(actual) >= 32:
                break
        if len(actual) >= 32:
            break
    assert [k for k, truth in actual] == [
        (a["field"], a["line"], a["box"]) for a in item["selected"]
    ]
    for method in g.NAMES:
        full = Counter()
        z = archive[method]
        obs = docs[method]
        matrix = item["methods"][method]
        for ((field, i, box), truth), hashes in zip(
            actual, matrix["examples"], strict=True
        ):
            text = ""
            if obs["regions"]:
                rec = obs["regions"][field]
                key = (
                    rec.get("cuts")
                    if method == "region"
                    else {r["number"]: r["cuts"] for r in rec["rows"]}[i]
                )
                if key is not None:
                    cuts = np.frombuffer(z.read(key), "<i4").reshape(-1, 6)
                    x, y, r, b = cuts[:, :4].T.astype(np.float64)
                    a0, b0, a1, b1 = box
                    chosen = np.nonzero(
                        (a0 * 2 <= x + r)
                        & (x + r < 2 * a1)
                        & (b0 * 2 <= y + b)
                        & (y + b < 2 * b1)
                    )[0]
                    order = chosen[np.argsort((x + r)[chosen], kind="stable")]
                    chars = names if method == "region" else by_code
                    text = "".join(letter(chars[v]) for v in cuts[order, 4] if v >= 0)
            # A two-row edit DP, independent from the fast path.
            prev = list(range(len(text) + 1))
            for a0, left in enumerate(truth, 1):
                now = [a0]
                for b0, right in enumerate(text, 1):
                    now.append(
                        min(
                            prev[b0] + 1, now[-1] + 1, prev[b0 - 1] + int(left != right)
                        )
                    )
                prev = now
            gap = prev[-1]
            assert hashes == [
                c.digest(truth),
                c.digest(text),
                len(truth),
                len(text),
                gap,
            ]
            full.update(
                dict(
                    rows=1,
                    exact=int(text == truth),
                    empty=int(not text),
                    edits=gap,
                    target=len(truth),
                    actual=len(text),
                )
            )
            tally["lines"] += 1
        assert all(matrix["counts"].get(k, 0) == z for k, z in full.items())
        assert (
            sum(matrix["counts"].get(k, 0) for k in ("delete", "insert", "replace"))
            == full["edits"]
        )


def measure(rows, report, mode, stats):
    formatted = [dict(id=m["id"], **m["methods"][mode]) for m in rows]
    for sub, k in (
        (formatted, "all"),
        ([x for x in formatted if x["mapped"]], "when_located"),
    ):
        v.group_report(
            dict(
                questions=len(sub),
                papers=len(set(j["id"] for j in sub)),
                methods=report[k],
            ),
            sub,
        )
    assert report["located"] == len(sub) and report["located_papers"] == len(
        set(j["id"] for j in sub)
    )
    limit = 0.0
    for key, details in report["paired"].items():
        a, b = key.split("-")
        matched = defaultdict(list)
        for r in formatted:
            j = r["methods"]
            if b in j and a in j:
                matched[r["id"]].append((j[a], j[b]))
        count = len(matched)
        draws = np.random.default_rng(30270114).choice(count, size=(10000, count))
        freq = (
            np.asarray([np.bincount(x, minlength=count) for x in draws], dtype=float)
            / count
        )
        for name, entry in details.items():
            change = [
                [float(x[name]) - float(y[name]) for x, y in pairs]
                for pairs in matched.values()
            ]
            macro = [math.fsum(vals) / len(vals) for vals in change]
            assert entry["papers"] == count and entry["pairs"] == sum(map(len, change))
            assert entry["gains"] == sum(d > 0 for p in change for d in p) and entry[
                "losses"
            ] == sum(d < 0 for p in change for d in p)
            ci = np.percentile(freq @ macro, [2.5, 97.5])
            limit = max(
                limit,
                abs(math.fsum(macro) / count - entry["delta"]),
                float(max(abs(ci - entry["ci"]))),
            )
            stats["intervals"] += 1
    assert limit < 2e-13
    return limit


def main(pin):
    t, b = s.begin(
        "check", c.check(s.path("result"), pin), s.R / "verify.py", ps.R / "verify.py"
    )
    result = s.read("result", pin)
    closure = g.checked(result["source"])
    source = papers.original("dev")[1]
    coords = iter(s.rows(result, g.MAP))
    diagnostic = iter(s.rows(result, g.SAMPLE))
    scores = iter(s.rows(result, g.CREDIT))
    stats = Counter()
    peak = 0.0
    for group in g.GROUPS:
        raw = []
        marks = defaultdict(Counter)
        for item, path, qs, docs, packs, sheets in g.corpus(closure, group):
            geom, fields = next(coords), next(diagnostic)
            assert (
                fields["id"] == geom["id"] == item["id"]
                and fields["group"] == geom["group"] == group
            )
            planes = geom["planes"]
            locator = locate(planes)
            check_rows(fields, docs, packs, planes, stats)
            for name in g.NAMES:
                marks[name].update(fields["methods"][name]["counts"])
            for ix, truth in enumerate(source[item["arxiv"]]["qas"]):
                row = next(scores)
                assert (
                    row["group"] == group
                    and row["number"] == ix
                    and row["id"] == item["id"]
                )
                for name in g.NAMES:
                    for mode in g.MODES:
                        recount(
                            row,
                            name,
                            docs[name],
                            qs,
                            truth,
                            mode,
                            planes,
                            locator,
                            stats,
                        )
                raw.append(row)
                stats["questions"] += 1
            stats["papers"] += 1
            if stats["papers"] % 8 == 0:
                print(group, dict(stats), flush=True)
        report = result["groups"][group]
        for k, m in marks.items():
            assert m == Counter(report["diagnostic"][k]["counts"])
            if m["target"]:
                assert report["diagnostic"][k]["fraction"] == m["edits"] / m["target"]
        for mode in g.MODES:
            peak = max(peak, measure(raw, report[mode], mode, stats))
    assert all(next(it, None) is None for it in (coords, diagnostic, scores))
    assert stats["papers"] == 88 and stats["questions"] == 297
    q = result["groups"]["new"]
    primary = q["anchor"]
    bars = {k: vals["hit5"]["ci"][0] for k, vals in primary["paired"].items()}
    a, e = marks["lines"], marks["region"]
    passed = (
        primary["located_papers"] >= 24
        and a["edits"] * e["target"] < e["edits"] * a["target"]
        and min(bars["lines-region"], bars["lines-lines/displaced"]) > 0
    )
    proposed = result["decision"]
    assert (
        passed == proposed["improved"]
        and (bars["lines-lines/bm25"] > 0) == proposed["ranking"]
        and (bars["predict-lines"] > 0) == proposed["predictive"]
    )
    s.finish(
        "check",
        t,
        b,
        verified=True,
        source=pin,
        counts=dict(stats),
        maximum=peak,
        decision=proposed,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
