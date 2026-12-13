"""Replay pixel coverage and scores from private streams, independently of the grader."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
import sys
import time
import zipfile
import fitz
import numpy as np
from radial.stream_sign_readings import native
from research import train_stream_extent as fit
from research import emit_stream_extent as emit
from research.audit_stream_entries import overlap, received
from research.stream_entry_inventory import BOOKS, source, original, fingerprint
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

RESULT = fit.OUT / "result.json"
FINAL = fit.OUT / "recount.json"
RELEASE = fit.OUT / "release.json"
ARMS = emit.KEYS


def verify(candidate, record):
    """Each signed cutoff maximizes strict decisions at <=5 percent false alarms."""
    matrix = np.array(record, dtype=float)
    valid = matrix[:, 0] > -1.5
    present = matrix[:, 1].astype(bool)
    top = (0, 0, 2.0)
    for val in np.unique(matrix[valid, 0]):
        idx = matrix[:, 0] >= val
        fp = int(np.count_nonzero(idx & ~present))
        if fp * 20 <= np.count_nonzero(~present):
            hits = int(matrix[idx & present, 2].sum())
            top = max(top, (hits, -fp, float(val)))
    if candidate != top[2]:
        raise ValueError("Wrong cutoff")
    return top


def best(arms, regions, key, i):
    options = arms[key]["options"]
    scores = arms[key]["scores"][i]
    assert len(options) == len(scores) and len(set(options)) == len(options)
    if not scores:
        assert arms[key]["best"][i] is None
        return -2.0, None

    def rank(j):
        rect = regions[options[j]]["proposal"]
        return scores[j], rect["score"], -rect["word"][1], -j

    ix = max(range(len(scores)), key=rank)
    assert arms[key]["best"][i] == ix
    return scores[ix], ix


def collect(part, k, reg, folders, docs, sheet, names, alphabet, thresholds, total):
    slot = reg["each"][k]["parts"][part]
    root = fit.path(k)
    for filename, dig in slot["files"].items():
        assert sha(root / part / filename) == dig
    assert sha(root / f"{part}.json") == slot["records"]
    keys = read(root / part / "key.json")
    target = read(root / f"{part}.json")
    requests = read(root / part / "scans.json")
    report = read(folders / f"{k}.json")
    index = []
    scores = []
    seq = zip(target, requests, report, strict=True)
    for pg, (page, ask, reply) in enumerate(seq):
        book = page["book"]
        img = original(docs[book][page["page"] - 1])
        assert fingerprint(img) == ask["pixels"] == reply["pixels"] == page["pixels"]
        assert list(img.size) == reply["size"] and ask["ids"] == reply["ids"]
        regions = reply["regions"]
        total.update(
            received(
                sheet,
                names,
                f"{k}-{pg}",
                alphabet,
                dict(candidates=regions, size=img.size, photo=img.convert("RGBA")),
            )
        )
        total["pages"] += 1
        values = overlap(regions, page["rows"], np.asarray(img))
        arms = reply["arms"]
        assert set(arms) == set(ARMS)
        for key in emit.NAMES:
            assert arms[key]["options"] == arms[key + "/pixels"]["options"]
        for ix, q in enumerate(ask["ids"]):
            truth = keys.pop(q)
            r = truth["row"]
            assert truth["page"] == pg
            positive = truth["case"] == "present"
            a, b, c, d = page["rows"][r]["right"]
            index.append((book, pg, truth["method"], positive, (d - b) * 1024 < 24, k))
            column = []
            for h, name in enumerate(ARMS):
                opts = arms[name]["options"]
                value, win = best(arms, regions, name, ix)
                emits = win is not None and value >= thresholds[name]
                if part == "test":
                    assert arms[name]["choices"][ix] == (win if emits else None)
                possible = any(values[r, z, 2] == 1 for z in opts)
                quality = values[r, opts[win]] if win is not None else [0] * 6
                column.append((value, emits, possible, *quality))
                total["decisions"] += 1
            scores.append(column)
    assert len(index) == slot["requests"] and not keys
    matrix = np.asarray(scores)
    if part == "dev":
        for h, key in enumerate(ARMS):
            verify(
                thresholds[key], [(s[0], x[3], s[5]) for x, s in zip(index, matrix[:, h], strict=True)]
            )
            total["cutoffs"] += 1
    return index, matrix


def summary(index, scores, claim, tally):
    book, page, form, positive, short, fold = map(np.array, zip(*index, strict=True))
    hit = (scores[:, :, 5] * scores[:, :, 1]).astype(np.int64)
    assert (
        len(index) == claim["requests"]
        and len(set(zip(book, page, fold, strict=True))) == claim["pages"]
    )
    expected = {"all", *BOOKS} | {
        b + "/" + s for b in BOOKS for s in ("type", "stream", "photo", "short", "long")
    }
    assert set(claim["summary"]) == expected
    for label, group in claim["summary"].items():
        volume, _, s = label.partition("/")
        subset = (book == volume) | (volume == "all")
        if s in ("long", "short"):
            subset &= short == (s == "short")
        elif s:
            subset &= form == s
        yes = subset & positive
        no = subset & ~positive
        if not yes.sum():
            assert not group
            continue
        assert set(group) == set(ARMS)
        for h, arm in enumerate(ARMS):
            tgt = group[arm]
            v = scores[yes, h]
            a = v[:, 1]
            hits = (v[:, 5] * a).sum()
            fp = scores[no, h, 1].sum()
            fields = dict(
                n=len(v),
                accepted=a.sum(),
                absent=no.sum(),
                false=fp,
                reachable=v[:, 2].sum(),
                row_no_threshold=v[:, 3].sum(),
                strict_no_threshold=v[:, 5].sum(),
                row=(v[:, 3] * a).sum(),
                strict=hits,
                tight=(v[:, 6] * a).sum(),
                mean_iou=(v[:, 4] * a).mean(),
                mean_ink_recall=(v[:, 7] * a).mean(),
                mean_ink_precision=(v[:, 8] * a).mean(),
                strict_rate=hits / len(a),
                false_rate=fp / no.sum(),
            )
            assert fields.keys() == tgt.keys() and all(abs(fields[n] - tgt[n]) < 1e-10 for n in fields)
            tally["summaries"] += 1
    if "comparisons" not in claim:
        return
    rng = np.random.default_rng(942012)
    weights = {}
    for vol in BOOKS:
        for k in range(5):
            pgs = sorted(set(page[(fold == k) & (book == vol)]))
            n = len(pgs)
            draws = rng.integers(n, size=10000 * n)
            counts = np.bincount(draws + np.arange(10000).repeat(n) * n, minlength=n * 10000).reshape(
                10000, n
            )
            for pg, occ in zip(pgs, counts.T, strict=True):
                weights[vol, k, pg] = occ
    ids = {t: i for i, t in enumerate(weights)}
    row = np.array([ids[t] for t in zip(book, fold, page, strict=True)])
    arrays = np.stack(list(weights.values()), axis=1)
    for b, section in claim["comparisons"].items():
        chosen = positive & ((book == b) | (b == "all"))
        members = row[chosen]
        denom = arrays @ np.bincount(members, minlength=len(ids))
        for name, record in section.items():
            c, p = map(ARMS.index, name.split(" vs "))
            d = hit[chosen, c] - hit[chosen, p]
            page_totals = np.bincount(members, weights=d, minlength=len(ids))
            percentiles = np.percentile((arrays @ page_totals) / denom, (2.5, 97.5))
            assert (
                record["n"] == len(d)
                and record["gains"] == (d > 0).sum()
                and record["losses"] == (d < 0).sum()
            )
            assert record["difference"] == d.mean() and np.allclose(
                record["interval"], percentiles, rtol=0, atol=1e-14
            )
            tally["intervals"] += 1


def main(pin):
    start = time.perf_counter()
    group = cpu()
    assert __debug__ and sha(RESULT) == pin and not (FINAL.exists() or RELEASE.exists())
    result = read(RESULT)
    assert sha(emit.CAL) == result["calibration"] and result["code"] == emit.code()
    dev = read(emit.CAL)
    reg = emit.verified(result["schedule"], result["fits"])
    alphabet = native()
    total = {}
    for part, claim in (("dev", dev), ("test", result)):
        totals = Counter()
        assert sha(emit.frozen(part)) == claim[part]
        record = read(emit.frozen(part))
        assert record["fits"] == claim["fits"] and record["registration"] == sha(fit.REG)
        work = emit.outputs(part)
        for filename, dig in record["files"].items():
            assert sha(work / filename) == dig
        index = []
        series = []
        with ExitStack() as resources:
            docs = {b: resources.enter_context(fitz.open(source(b))) for b in BOOKS}
            sheet = resources.enter_context(zipfile.ZipFile(work / "pages.zip"))
            names = set(sheet.namelist())
            assert len(names) == len(sheet.namelist())
            for k in fit.SPLITS:
                entries, values = collect(
                    part, k, reg, work, docs, sheet, names, alphabet, dev["cutoffs"][k], totals
                )
                index.extend(entries)
                series.append(values)
                print(part, k, dict(totals), flush=True)
            assert not names
        summary(index, np.concatenate(series), claim, totals)
        total[part] = dict(totals)
    assert total["dev"]["cutoffs"] == 40 and total["test"]["intervals"] == 18
    eligible = True
    for b in BOOKS:
        for f, t in (("type", 0.70), ("stream", 0.55), ("photo", 0.55)):
            eligible &= result["summary"][b + "/" + f]["conditional"]["strict_rate"] >= t
        eligible &= result["summary"][b]["conditional"]["false_rate"] <= 0.10
    for b, control, limit in (
        ("all", "locator", 0.0),
        ("jin-root", "locator", 0.0),
        ("jin-affix", "locator", -0.03),
        ("all", "conditional/pixels", 0.0),
    ):
        lo = result["comparisons"][b]["conditional vs " + control]["interval"][0]
        eligible &= lo > limit
    assert eligible == result["eligible"] == all(result["rules"].values())
    claims = dict(
        result=pin,
        verified=True,
        eligible=eligible,
        counts=total,
        resources=receipt(group, start),
        source=sha(__file__),
        pixels=sha("research/audit_stream_entries.py"),
    )
    write(FINAL, claims)
    write(RELEASE, dict(result=pin, recount=sha(FINAL), eligible=eligible))
    print(sha(FINAL), sha(RELEASE), claims, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
