"""Recover all addressed cells before scoring a response against the directory."""

from collections import Counter, defaultdict
import sys
import unicodedata
from zipfile import ZipFile
import numpy as np
from equisymbol.paired_stream import PairedStrip
from equisymbol.column_reading import scan
from . import capture, project, observe, emit, study as s
from .study import c

DETAIL = "credits.jsonl.gz"
SEED = 30270429
KEYS = (
    "exact",
    "located",
    "available",
    "conveyed",
    "refused",
    "complete",
    "other",
    "exchanged_number",
    "elsewhere",
)
ALL = ("page", "small", "support")
CONDITIONS = observe.modes()
FIELDS = capture.FIELDS + ["parking"]


def normal(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def matches(text, gold, index):
    x, y = normal(text), normal(gold)
    if index == 0:
        x = x.removesuffix(".")
        y = y.removesuffix(".")
    return bool(y) and x == y


def radius(centers, box):
    if not centers or box is None:
        return None
    x, y, r, b = box
    return sum(bool(p and x <= p[0] < r and y <= p[1] < b) for p in centers) / len(
        centers
    )


def restore(store, sha):
    return PairedStrip.loads(emit.action(store, sha))


def replay(result, seen, source):
    shots = list(s.rows(seen, observe.RECORDS))
    responses = iter(s.rows(result, emit.OUTPUTS))
    rows = []
    stats = Counter()
    with ZipFile(s.file(seen, observe.PHOTOS)) as view, ZipFile(
        s.file(result, emit.PIXELS)
    ) as ans:

        def find(blob):
            return restore(ans, blob)

        for x, ref in zip(shots, s.rows(source, project.BOOK), strict=True):
            assert (
                x["id"] == ref["id"]
                and x["lang"] == ref["lang"]
                and x["family"] == ref["family"]
            )
            for mode in CONDITIONS:
                site = x["views"][mode]
                plane = mode.split("_")[0]
                if not site["error"]:
                    full = restore(view, site["sha"])
                    assert len(full) == len(site["text"]) == site["cells"]
                    if plane != "typed":
                        assert site["source"] == ref[plane]
                        scan.verify(
                            project.image(site["source"]),
                            type("Record", (), {"eqr": full.eqr})(),
                            site["cuts"],
                        )
                        stats["pictures"] += 1
                for i, q in enumerate(x["q"]):
                    restore(view, q)
                    for method in emit.READERS:
                        r = next(responses)
                        assert (
                            r["id"],
                            r["index"],
                            r["q"],
                            r["reader"],
                            r["mode"],
                            r["page"],
                        ) == (x["id"], i, q, method, mode, site.get("sha"))
                        a = r["reply"]
                        stamp = dict(
                            id=x["id"],
                            family=x["family"],
                            mode=mode,
                            lang=x["lang"],
                            reader=method,
                            index=i,
                            field=FIELDS[i],
                            status=a["status"],
                        )
                        assert (a["status"] == "missing") == bool(site["error"])
                        centers = []
                        if a["status"] not in ("missing", "error"):
                            tr = a["trace"]
                            assert (
                                tr["input_sha256"] == r["page"]
                                and tr["question_sha256"] == r["q"]
                                and tr["method"] == method
                            )
                            assert tr["reply_sha256"] == a["packet"]
                            if method == "page":
                                assert (
                                    result["parameters"] == tr["parameters"]
                                    and a["stop"] == tr["writing"]["stop"]
                                )
                                assert a["text"] == "".join(
                                    y["written"] for y in tr["writing"]["steps"]
                                )
                                assert (tr["writing"]["steps"][-1]["action"] == 0) == (
                                    a["stop"] == "eos"
                                )
                            if a["packet"]:
                                left, right = a["bounds"]
                                quote = find(a["citation"])
                                new = find(a["packet"])
                                assert (
                                    quote == full.select(left, right)
                                    and new.reading == quote.reading
                                )
                                if method == "page":
                                    assert (
                                        new.reading == new.original
                                        and a["citation"] == tr["citation_sha256"]
                                    )
                                assert a["text"] == site["text"][left:right]
                                stats["quotations"] += 1
                                if plane != "typed":
                                    locations = site["cuts"][left:right]
                                    centers = [
                                        p
                                        for char, p in zip(
                                            a["text"],
                                            scan.centers(locations),
                                            strict=True,
                                        )
                                        if not char.isspace()
                                    ]
                                    stats["nonspace"] += len(centers)
                            else:
                                assert (
                                    a["status"] == "declined"
                                    and method == "page"
                                    and not a["citation"]
                                    and not a["text"]
                                )
                        rows.append((stamp, a, site, centers))
    assert next(responses, None) is None and len(rows) == result["total"]
    return rows, stats


def score_one(prefix, a, site, centers, truth, other, *, support=False):
    row = {**prefix}
    method = row["reader"]
    i = row["index"]
    if support:
        assert method == "small"
        row.update(reader="support")
    allow = a["status"] not in ("error", "missing")
    decline = allow and (a["status"] == "declined" or (support and not a["accepted"]))
    done = allow and not decline and a["status"] == "answer"
    reply = a["text"] if done else ""
    pos = i < 4
    view = row["mode"].split("_")[0]
    where = truth[view][i] if pos and view != "typed" else None
    expected = truth["expected"]
    credit = bool(done and matches(reply, expected[i], i)) if pos else bool(decline)
    local = radius(centers, where) if done else None
    printed = normal(site.get("text", ""))
    value = normal(expected[i]) if pos else ""
    if i == 0:
        value = value.removesuffix(".")
    row.update(
        exact=credit,
        located=bool(credit and pos and local is not None and local >= 0.8),
        center_fraction=local,
        available=bool(allow),
        refused=bool(decline),
        complete=bool(done),
        other=bool(pos and done and matches(reply, other["expected"][i], i)),
        exchanged_number=bool(
            i in (1, 2) and done and matches(reply, expected[3 - i], 3 - i)
        ),
        elsewhere=bool(
            pos
            and done
            and not credit
            and any(
                matches(reply, gold, j) for j, gold in enumerate(expected[:4]) if j != i
            )
        ),
        conveyed=bool(pos and value and value in printed),
        sha=a.get("packet"),
        cut=a.get("citation"),
    )
    return row


def grouped(rows):
    def counts(group):
        return dict(size=len(group), **{k: sum(int(y[k]) for y in group) for k in KEYS})

    def details(group):
        positive = [v for v in group if v["index"] < 4]
        tally = Counter(v["id"] for v in positive if v["exact"])
        return dict(
            primary=counts(positive),
            complete_cards=sum(n == 4 for n in tally.values()),
            by_field={f: counts([v for v in group if v["field"] == f]) for f in FIELDS},
        )

    def subset(method, mode):
        items = [v for v in rows if v["reader"] == method and v["mode"] == mode]
        return {
            code: details([v for v in items if code == "all" or v["lang"] == code])
            for code in ("all", "en", "tc")
        }

    return {m: {a: subset(m, a) for a in CONDITIONS} for m in ALL}


def contrast(rows, method, view, column):
    table = defaultdict(dict)
    for v in rows:
        if (
            v["reader"] != method
            or not v["mode"].startswith(view + "_")
            or (column == "refused") != (v["index"] == 4)
        ):
            continue
        address = (v["family"], v["lang"], v["index"])
        table[address][v["mode"].split("_")[1]] = int(v[column])
    buckets = defaultdict(list)
    for (fam, lang, i), z in table.items():
        buckets[fam].append(z["columns"] - z["lines"])
    count = 2 if column == "refused" else 8
    assert buckets and all(len(x) == count for x in buckets.values())
    dif = np.asarray([buckets[key] for key in sorted(buckets)])
    means = dif.mean(1)
    boot = np.random.Generator(np.random.PCG64(SEED)).integers(
        0, len(means), size=(10000, len(means))
    )
    low, high = np.quantile(means[boot].mean(1), [0.025, 0.975])
    return dict(
        items=int(dif.size),
        districts=len(means),
        gain=int((dif > 0).sum()),
        loss=int((dif < 0).sum()),
        mean=float(means.mean()),
        ci=[float(low), float(high)],
    )


def reduce(rows, kept):
    estimates = grouped(rows)
    effects = {
        k: {
            v: {a: contrast(rows, k, v, a) for a in ("exact", "located", "refused")}
            for v in project.VIEWS
        }
        for k in ALL
    }
    main = effects["page"]
    ok = all(main["original"][a]["ci"][0] > 0 for a in ("exact", "located"))
    field = estimates["page"]["original_columns"]
    adequate = all(
        2 * field[script]["primary"]["located"] >= field[script]["primary"]["size"]
        for script in ("en", "tc")
    )
    limits = dict(
        improvement=ok,
        levels=adequate,
        retention=kept["single"] == kept["count"],
        negative=main["original"]["refused"]["mean"] >= -0.03,
        exchange=all(main["exchanged"][k]["mean"] > 0 for k in ("exact", "located")),
    )
    return estimates, effects, dict(checks=limits, default=all(limits.values()))


def main(pin):
    t, b = s.begin(
        "score",
        s.R / "grade.py",
        *observe.CODE,
        s.R / "emit.py",
        c.check(s.path("outputs"), pin),
    )
    result = s.read("outputs", pin)
    seen = s.read("observations", result["observations"])
    source = s.read("projection", seen["projection"])
    table, stats = replay(result, seen, source)
    print("verified", len(table), stats, flush=True)
    gold = list(s.rows(source, project.KEYS))
    lookup = {v["id"]: v for v in gold}
    next_one = {v["id"]: gold[(i + 2) % len(gold)] for i, v in enumerate(gold)}
    rows = []
    for head, a, site, centers in table:
        key = head["id"]
        assert (
            next_one[key]["lang"] == head["lang"]
            and next_one[key]["family"] != head["family"]
        )
        for toggle in [False, True] if head["reader"] == "small" else [False]:
            rows.append(
                score_one(
                    head, a, site, centers, lookup[key], next_one[key], support=toggle
                )
            )
    assert len(rows) == len(gold) * len(FIELDS) * len(CONDITIONS) * len(ALL)
    files = {DETAIL: c.rows(s.W / DETAIL, rows)}
    estimates, effects, verdict = reduce(rows, seen["retention"])
    print(effects["page"], verdict, flush=True)
    s.finish(
        "score",
        t,
        b,
        outputs=pin,
        observations=result["observations"],
        projection=seen["projection"],
        files=files,
        estimates=estimates,
        effects=effects,
        decision=verdict,
        checked=dict(stats),
        seed=SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
