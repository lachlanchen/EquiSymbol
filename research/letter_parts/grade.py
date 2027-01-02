"""Only after reopening every returned stream, compare print and exact answer quality."""

from collections import Counter, defaultdict
import re
import sys
import numpy as np
from rapidfuzz.distance import Levenshtein
from equisymbol.letter_parts import alphabet as a
from . import capture, print_pages as pp, replies, study as s
from .study import c

DATA = "outcomes.gz"
FACES = tuple(pp.r.FACES)
CAMERAS = ("flat", "parts")
MODES = (*CAMERAS, "displaced", "typed")
DRAW = 10000
LETTERS = tuple(a.HELD)
FIELDS = pp.FIELDS


def edits(src, read):
    text = "" if read is None else a.tidy(read)
    ops = Levenshtein.editops(src, text)
    actual = Counter(src)
    predicted = Counter(text)
    changed = Counter(src[item.src_pos] for item in ops if item.tag != "insert")
    kind = Counter(
        (item.tag, src[item.src_pos]) for item in ops if item.tag != "insert"
    )
    count = Counter(item.tag for item in ops)
    assert len(ops) == Levenshtein.distance(src, text)
    assert len(src) + count["insert"] - count["delete"] == len(text)
    summary = dict(
        chars=len(src),
        edits=len(ops),
        replaced=count["replace"],
        inserted=count["insert"],
        deleted=count["delete"],
        missing=int(read is None),
        perfect=int(src == text),
        fields=1,
    )
    for k in LETTERS:
        summary["given_" + k] = actual[k]
        summary["read_" + k] = predicted[k]
        summary["same_" + k] = actual[k] - changed[k]
        summary["changed_" + k] = kind["replace", k]
        summary["lost_" + k] = kind["delete", k]
    summary["given"] = sum(actual[k] for k in LETTERS)
    summary["same"] = sum(summary["same_" + k] for k in LETTERS)
    return summary


def words(t):
    return Counter(re.findall(r"\w+|[^\w\s]", a.tidy(t)))


def f1(gold, reply):
    x, y = words(gold), words(reply)
    n = sum(x.values()) + sum(y.values())
    return (2 * sum((x & y).values())) / n if n else 0.0


def hits(text, fragment):
    if fragment:
        pos = text.find(fragment)
        while pos >= 0:
            yield pos, pos + len(fragment)
            pos = text.find(fragment, pos + 1)


def intersection(page, answer, centres, cuts):
    # IoU in the original picture. Never move the system's selected interval.
    assert len(centres) == len(page)
    lines = []
    for rect in cuts:
        if rect is None:
            continue
        x, y, r, b = rect
        if lines and (lines[-1][1], lines[-1][2], lines[-1][3]) == (y, x, b):
            lines[-1][2] = r
        else:
            lines.append(list(rect))
    inside = set()
    for i, loc in enumerate(centres):
        if loc:
            h, k = loc
            if any(x <= h < r and y <= k < b for x, y, r, b in lines):
                inside.add(i)
    best = 0.0
    possible = 0
    for i, j in hits(page, answer):
        span = {z for z in range(i, j) if centres[z]}
        if not span:
            continue
        possible += 1
        best = max(best, len(span & inside) / len(span | inside))
    return dict(iou=best, covered=len(inside), possible=possible)


def language(record, targets, page, labels, points=None, cuts=None):
    assert targets and all(targets)
    answer = record["reply"]
    text = a.tidy(answer["text"]) if answer else ""
    exact = int(bool(answer and answer["stop"] == "eos" and text in targets))
    status = record["missing"] or answer["status"]
    entry = dict(
        total=1,
        exact=exact,
        f1=max(f1(g, text) for g in targets),
        any_source=int(any(g in page for g in targets)),
        available=int(any(g in a.tidy(labels or "") for g in targets)),
        answered=int(status == "answer"),
        declined=int(status == "declined"),
        capped=int(status == "limit"),
        width=int(status == "width"),
        failed=int(status == "input"),
        multiple=int(bool(answer and answer["matches"] > 1)),
        printed=int(bool(answer and answer["packet"])),
        with_held=int(any(k in text for k in LETTERS)),
        target_held=int(any(any(k in g for k in LETTERS) for g in targets)),
    )
    assert (
        sum(entry[k] for k in ("answered", "declined", "capped", "width", "failed"))
        == 1
    )
    detail = None
    if record["mode"] in CAMERAS:
        if exact:
            left, right = answer["interval"]
            assert labels is not None and a.tidy(labels[left:right]) == text and cuts
            detail = intersection(page, text, points, cuts[left:right])
        entry.update(
            located=int(bool(detail and detail["iou"] >= 0.8)),
            no_location=int(bool(detail and detail["possible"] == 0)),
            low_iou=int(
                bool(detail and detail["possible"] > 0 and detail["iou"] < 0.8)
            ),
        )
        assert exact == entry["located"] + entry["no_location"] + entry["low_iou"]
    return entry, detail


def opened(pin):
    check = s.read("reopen", pin)
    doc = s.read("replies", check["answers"])
    sensors = s.read("capture", check["capture"])
    pages = s.read("print", sensors["print"])
    pop = s.read("population", check["population"])
    assert (
        doc["capture"] == check["capture"]
        and pages["population"] == sensors["population"] == check["population"]
    )
    assert (
        check["checks"]["sealed"] + sum(check["missing"].values())
        == doc["total"]
        == pop["passages"] * 7
    )
    for manifest in (sensors, doc, pages):
        for filename in manifest["files"]:
            s.file(manifest, filename)
    assert check["checks"]["written"] == check["checks"]["citations"]
    return check, doc, sensors, pages, pop


def collect(parts):
    check, doc, sensors, pages, pop = parts
    traces = {
        (v["rank"], v["face"], v["mode"], v["kind"]): v
        for v in s.rows(sensors, capture.TRACES)
    }
    refs = {(v["rank"], v["face"]): v for v in s.rows(pages, pp.CENTRES)}
    assert len(traces) == 8 * pop["passages"] and len(refs) == 2 * pop["passages"]
    requests = list(s.rows(pop, pp.r.PAGES))
    original_fields = {row["rank"]: row["p"] for row in requests}
    # Recreate proposed text for the typed control from the actual packet.
    from zipfile import ZipFile

    _, wide, _ = replies.alphabet_pair()
    typed = {}
    with ZipFile(s.file(sensors, capture.PACKETS)) as z:
        for rec in s.rows(sensors, capture.READINGS):
            if rec["mode"] == "typed":
                keys = wide.observed(pp.contents(z, rec["p"], "eqr"))
                typed[rec["rank"]] = "".join(
                    wide.ink.names[k] if k >= 2 else "�" for k in keys
                )
    replies_all = iter(s.rows(doc, replies.DECISIONS))
    for r, bank in zip(requests, s.rows(pop, pp.r.REFS), strict=True):
        i = r["rank"]
        assert i == bank["rank"] and r["lang"] == bank["lang"]
        basics = {k: r[k] for k in ("rank", "lang", "title")}
        supplied = bank["gold"]
        held = any(k in (r["p"] + r["q"]) for k in LETTERS)
        for _ in range(7):
            v = next(replies_all)
            mode, face = v["mode"], v["face"]
            assert i == v["rank"] and r["lang"] == v["lang"]
            loc = None
            cuts = None
            camera = None
            if mode == "typed":
                labels = typed[i]
            elif mode in CAMERAS:
                page = traces[i, face, mode, "p"]
                labels = page["labels"]
                loc = refs[i, face]["centres"]["p"]
                cuts = page["trail"]["cuts"] if page["trail"] else None
                camera = {}
                for tag in FIELDS:
                    observed = traces[i, face, mode, tag]
                    assert (
                        observed["packet"] == v[tag]
                        and observed["source"] == refs[i, face][tag]
                    )
                    camera[tag] = edits(r[tag], observed["labels"])
            else:
                assert mode == "displaced" and v["source"] != i
                other = traces[v["source"], face, "parts", "p"]
                assert other["packet"] == v["p"]
                labels = other["labels"]
            qa, detail = language(
                v, supplied, original_fields[v["source"]], labels, loc, cuts
            )
            yield dict(
                **basics,
                held=held,
                face=face,
                mode=mode,
                camera=camera,
                qa=qa,
                detail=detail,
            )
    assert next(replies_all, None) is None


def totals(collection):
    stats = Counter()
    for obj in collection:
        stats.update(obj)
    return dict(stats)


def aggregate(v):
    out = dict(qa=totals(r["qa"] for r in v))
    if v and v[0]["mode"] in CAMERAS:
        field = {k: totals(row["camera"][k] for row in v) for k in FIELDS}
        x = totals(field.values())
        x["cer"] = 100 * x["edits"] / x["chars"]
        out.update(camera=x, fields=field)
    return out


def estimate(values, indices, weights=None):
    # Each row is the total of both typefaces for one distinct title.
    x = np.asarray(values, dtype=np.float64)
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=np.float64)
    draws = x[indices].sum(axis=1) / w[indices].sum(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(point=float(x.sum() / w.sum()), low=float(lo), high=float(hi))


def per_article(rows, mode, field, area):
    return sum(
        d[area][field] if area == "qa" else sum(v[field] for v in d[area].values())
        for d in rows
        if d["mode"] == mode
    )


def summary(batch):
    groups = defaultdict(list)
    for v in batch:
        groups[v["title"]].append(v)
    title = list(groups.values())
    n = len(title)
    assert n >= 64
    expected = {("typed", "")} | {(m, f) for f in FACES for m in replies.WRITTEN}
    for rows in title:
        assert len(rows) == 7 and {(v["mode"], v["face"]) for v in rows} == expected
        assert len({r["rank"] for r in rows}) == 1
    at = np.random.Generator(np.random.PCG64(s.SEED)).integers(n, size=(DRAW, n))

    def vector(mode, name, area="qa"):
        return np.asarray([per_article(rows, mode, name, area) for rows in title])

    ref = vector("flat", "chars", "camera")
    assert np.array_equal(vector("parts", "chars", "camera"), ref)
    reduction = vector("flat", "edits", "camera") - vector("parts", "edits", "camera")
    table = {m: aggregate([v for v in batch if v["mode"] == m]) for m in MODES}
    comparison = {"edit_reduction": estimate(reduction * 100, at, ref)}
    changes = {}

    def pair(left, right, key, tag):
        delta = (vector(left, key) - vector(right, key)) / 2
        comparison[tag] = estimate(delta, at)
        up = down = 0
        for members in title:
            one = {
                (v["mode"], v["face"]): v["qa"][key]
                for v in members
                if v["mode"] in (left, right)
            }
            for f in FACES:
                up += one[left, f] > one[right, f]
                down += one[left, f] < one[right, f]
        if key != "f1":
            assert abs(delta.sum() * 2 - up + down) < 1e-8
        changes[tag] = dict(gain=up, loss=down)

    pair("parts", "flat", "exact", "exact")
    pair("parts", "flat", "located", "located")
    pair("parts", "displaced", "exact", "contrast")
    pair("parts", "flat", "f1", "f1")
    tray = table["parts"]["camera"]
    tests = dict(
        optical=comparison["edit_reduction"]["low"] > 0 and tray["same"] > 0,
        recovery_gain=tray["same"] > table["flat"]["camera"]["same"],
        qa=comparison["exact"]["low"] > 0 and comparison["located"]["low"] > 0,
        half=table["parts"]["qa"]["located"] >= n,
        original=comparison["contrast"]["low"] > 0,
        no_large_loss=comparison["exact"]["point"] >= -0.03,
    )
    return dict(
        titles=n,
        held=sum(bool(v[0]["held"]) for v in title),
        table=table,
        both={
            mode: {k: int((vector(mode, k) == 2).sum()) for k in ("exact", "located")}
            for mode in CAMERAS
        },
        faces={
            f: {
                m: aggregate([v for v in batch if v["face"] == f and v["mode"] == m])
                for m in replies.WRITTEN
            }
            for f in FACES
        },
        strata={
            label: {
                m: aggregate([v for v in batch if v["held"] == val and v["mode"] == m])
                for m in MODES
            }
            for label, val in (("present", True), ("absent", False))
        },
        changes=changes,
        comparisons=comparison,
        tests=tests,
    )


def decide(report):
    if set(report) != set(pp.r.TEXTS):
        raise ValueError("Incomplete language report")

    def all_languages(*keys):
        return all(row["tests"][k] for row in report.values() for k in keys)

    return dict(
        visual=all_languages("optical"),
        answer=all_languages("qa"),
        application=all_languages("optical", "half", "original", "no_large_loss"),
        held_gain=all_languages("recovery_gain"),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "reopen.py",
        s.path("reopen"),
        s.A / "printing.md",
        s.R / "replies.py",
        s.R / "print_pages.py",
        "tests/test_letter_score.py",
    )
    parts = opened(pin)
    inputs = list(collect(parts))
    report = {}
    for lang in pp.r.TEXTS:
        row = summary([v for v in inputs if v["lang"] == lang])
        report[lang] = row
        prior = parts[-1]["counts"][lang]
        for mode in CAMERAS:
            totals = row["table"][mode]
            assert totals["camera"]["chars"] == prior["counts"]["chars"] * 2
            for k in LETTERS:
                assert totals["camera"]["given_" + k] == prior["held"][k] * 2
        assert row["held"] == prior["withheld_rows"]
        print(lang, row["comparisons"], row["tests"], flush=True)
    tests = decide(report)
    print(tests, flush=True)
    files = {DATA: c.rows(s.W / DATA, inputs)}
    s.finish(
        "result",
        t,
        b,
        reopen=pin,
        files=files,
        rows=len(inputs),
        report=report,
        decision=tests,
        seed=s.SEED,
        draws=DRAW,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
