"""Independent reconstruction of printed transfer, physical outputs and paired comparisons."""

from __future__ import annotations
from base64 import b64decode
from collections import Counter, defaultdict
from hashlib import sha256
import sys
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import cv2
import torch
from rapidfuzz.distance import Levenshtein
from radial.stream_capture import upright
from radial.stream_vision import image_from
from radial.stream_exchange import loads
from radial.stream_optical_words import recover
from research import grade_stream_crop_readings as grade, audit_stream_flow as prior
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

HERE = "research/check_stream_crop_readings.py"
out = grade.out
RECEIPT = out.m.PUBLIC / "verification.json"
METHODS = ("line", "field", "cuts", "tone")
STYLES = ("clean", "noisy")
CONTRASTS = ("cuts_vs_field", "tone_vs_field", "tone_vs_cuts", "cuts_vs_line", "tone_vs_line")


def digest(b):
    return sha256(b).hexdigest()


def print_proof(extra, labels):
    catalog = prior.base
    id_, body, previous = out.test.exclusion()
    counts = Counter()
    faces = {}
    group = ""
    with ZipFile(out.test.PIXELS) as archive:
        for i, (x, r) in enumerate(zip(extra, labels, strict=True)):
            kind = r["collection"]
            if kind != group:
                group = kind
                corpus = catalog.Corpus(group, "dev")
            key, ref = corpus.get(r["index"], 480)
            check = digest("".join(ref.split()).casefold().encode())
            assert (
                r["text"] == ref
                and key == r["identity"]
                and r["id"] == x["id"] == i
                and check == r["body"]
            )
            assert len(ref) >= 144 and key not in id_ and check not in body
            id_.add(key)
            body.add(check)
            family = (r["font"], r["size"])
            if family not in faces:
                faces[family] = catalog.Press(*family)
            seed = int(digest((key + "/0931/type").encode())[:15], 16)
            assert r["seed"] == seed
            gray, layout = faces[family].print(ref, seed)
            assert list(map(list, layout)) == r["layout"]
            margins = np.random.default_rng(seed).integers(0, 38, size=(2, 2))
            for style, p in zip(
                STYLES, prior.editions(np.pad(gray, margins, constant_values=255)), strict=True
            ):
                k = digest(p)
                assert k not in previous and k == x["images"][style] and archive.read(k) == p
                previous.add(k)
            counts[kind] += 1
    return dict(verified=len(labels) * 2, distinct=len(labels), sources=dict(counts))


def images(rows, asked, extra, logs, joint):
    flow = out.flow
    plan = flow.flow.Model.load(out.read_lines.PIN)
    inventory = out.m.ALPHABET.read_text()
    old_articles = [("article", r) for r in asked]
    old_pages = [("old", r) for r in logs["sources"]]
    additional = [
        ("additional", dict(key=r["id"], photo=r["images"][s], style=s)) for r in extra for s in STYLES
    ]
    count = Counter()
    seen = set()
    with ZipFile(out.ROOT / "sources.zip") as tape, ZipFile(out.test.PIXELS) as images:
        for (kind, ref), r in zip(old_articles + old_pages + additional, rows, strict=True):
            assert r["kind"] == kind and all(r[k] == ref[k] for k in ("key", "photo", "style"))
            if kind != "additional":
                assert (
                    r["file"] == ref["file"]
                    and r["transcript"] == ref["transcript"]
                    and r["layout"] == ref["layout"]
                )
            elif r["file"]:
                k = r["file"]
                seen.add(k)
                wire = tape.read(k)
                assert digest(wire) == k
                cuts = joint.read(loads(wire, joint)).cells
                assert cuts.fingerprint == r["source_fp"]
                view = SimpleNamespace(deskew=r["deskew"], orientation=SimpleNamespace(turns=r["turns"]))
                page = upright(image_from(images.read(r["photo"])), view)
                for letter, c, (rect, mode, _, proposal, _) in zip(
                    r["transcript"], cuts.cells, r["layout"], strict=True
                ):
                    if rect is None:
                        assert mode == "layout" and letter in " \n"
                        count["layout"] += 1
                    else:
                        assert page.crop(rect).tobytes() == c.rgba and letter == proposal
                        count["rectangles"] += 1
            else:
                count["failed"] += 1
                assert r["error"] and not r["transcript"]
            raw = r["transcript"]
            assert len(raw) == len(r["layout"])
            rebuilt = {"line": raw}
            for mode in METHODS[1:]:
                codes = b64decode(r["codes"][mode], validate=True)
                assert len(codes) == 4 * len(raw)
                rebuilt[mode] = "".join(
                    inventory[recover(codes[s : s + 4])] for s in range(0, len(codes), 4)
                )
                count["symbols"] += len(raw)
                assert rebuilt[mode] == r["proposals"][mode]
            cuts = flow.flow.read(plan, raw, r["layout"])
            for mode, s in rebuilt.items():
                # Only a separator proposed at a boundary may be replaced.
                u = list(s)
                for b in cuts.breaks:
                    assert raw[b.at] == "\n"
                    u[b.at] = flow.flow.LABELS[b.choice]
                assert "".join(u) == r["versions"][mode]
        assert set(tape.namelist()) == seen
    return dict(count)


def questions(asked, entries, codec, joint):
    pool = {}
    req = []
    for q, r in zip(asked, entries["pages"][: len(asked)], strict=True):
        for variant in ("cuts", "tone"):
            for j, prompt in enumerate(q["questions"]):
                txt = out.flow.old.inputs.parallel.reading(r["versions"][variant], prompt, q["lang"])
                ids, lost = out.flow.old.inputs.parallel.chat_ids(txt, codec, "native", 48)
                key = digest(np.asarray(ids, dtype="<i4").tobytes())
                assert pool.setdefault(key, ids) == ids
                req.append(
                    dict(
                        id=q["key"],
                        number=j,
                        arm=r["style"] + "-" + variant,
                        task="read",
                        answer=key,
                        lost=lost,
                    )
                )
    assert len(req) == 1376 and req == entries["requests"]
    total = len(pool)
    used = set()
    glyphs = 0
    with ZipFile(out.ROOT / "pixels.zip") as z:
        for response in entries["replies"]:
            assert pool.pop(response["key"]) == response["prompt"]
            glyphs += out.flow.prior.check_reply(z, joint.alphabet, joint, response)
            used.add(response["wire"])
        assert not pool and set(z.namelist()) == used
    return dict(logical=len(req), physical=total, cells=glyphs, distinct=len(used))


def compare(table, values, drift, lower=False):
    assert set(table) == set(CONTRASTS)
    for k in CONTRASTS:
        i, j = k.split("_vs_")
        d = np.array(values[i]) - np.array(values[j])
        if lower:
            d = -d
        n = len(d)
        r = table[k]
        assert r["n"] == n and r["wins"] == (d > 0).sum() and r["losses"] == (d < 0).sum()
        rng = np.random.default_rng(770809)
        b = np.concatenate([np.mean(d[rng.integers(0, n, size=(500, n))], axis=1) for _ in range(20)])
        b.sort()

        def percentile(p):
            point = p * (len(b) - 1)
            left = int(point)
            return b[left] + (b[left + 1] - b[left]) * (point - left)

        deviation = [
            abs(float(d.mean()) - r["mean"]),
            abs(percentile(0.025) - r["limits"][0]),
            abs(percentile(0.975) - r["limits"][1]),
        ]
        assert max(deviation) < 1e-12
        drift.extend(deviation)
    return len(CONTRASTS)


def documents(entries, labels, logs, lines, result, drift):
    kinds = ("article", "old", "additional")
    index = defaultdict(list)
    it = iter(lines)
    for i, r in enumerate(entries):
        for reader in METHODS:
            line = next(it)
            expected = labels[r["kind"]][r["key"]]
            y = r["versions"][reader]
            raw = y
            if i < len(logs["boundaries"]) and reader in ("line", "field"):
                y = logs["boundaries"][i]["versions"]["learned-" + reader]
            ref = expected["text"]
            assert line["collection"] == expected["collection"]
            assert (r["kind"], r["key"], reader, r["style"]) == tuple(
                line[k] for k in ["kind", "key", "reader", "style"]
            )
            assert (
                len(ref) == line["chars"]
                and int(ref == y) == line["correct"]
                and int(raw != y) == line["replay_change"]
            )
            assert (
                Levenshtein.distance(ref, y) == line["edits"] and line["edits"] / len(ref) == line["cer"]
            )
            assert line["breaks"] == ref.count("\n") and line["returns"] == y.count("\n")
            index[r["kind"], reader].append(line)
    assert next(it, None) is None
    draws = 0
    for kind in kinds:
        for style in (*STYLES, "paired"):
            criteria = result[kind][style]
            table = {}
            for reader in METHODS:
                view = [x for x in index[kind, reader] if style == "paired" or x["style"] == style]
                block = criteria["readers"][reader]
                assert len(view) == block["n"]
                for k in (
                    "chars",
                    "edits",
                    "correct",
                    "space_error",
                    "space_added",
                    "replay_change",
                    "returns",
                    "breaks",
                    "retained",
                    "failure",
                ):
                    assert block[k] == sum(x[k] for x in view)
                assert block["micro"] == block["edits"] / block["chars"]
                per = defaultdict(list)
                for x in view:
                    per[x["key"]].append(x["cer"])
                assert all(len(vals) == (2 if style == "paired" else 1) for vals in per.values())
                table[reader] = [sum(vals) / len(vals) for vals in per.values()]
                prior.audit.compare(sum(table[reader]) / len(table[reader]), block["macro"], drift)
            draws += compare(criteria["saved"], table, drift, True)
    return draws


def answers(labels, logs, records, scored, summary, err):
    keyset = prior.audit.keyset(labels)
    sources = {r["id"]: r for r in labels}
    buckets = defaultdict(dict)
    it = iter(scored)
    for z in (logs, records):
        replies = {r["key"]: r for r in z["replies"]}
        for q in z["requests"]:
            if z is logs:
                if "-learned-" not in q["arm"]:
                    continue
                q = dict(q, arm=q["arm"].replace("-learned-", "-"))
            a, b = prior.audit.ballot(q, replies[q["answer"]], sources[q["id"]], keyset)
            r = next(it)
            prior.audit.compare(a | b, r, err)
            style, mode = q["arm"].split("-")
            k = style + "_" + r["lang"]
            pair = (q["id"], q["number"])
            assert pair not in buckets[k, mode]
            buckets[k, mode][pair] = r
    assert next(it, None) is None
    count = 0
    for k in summary:
        units = [r["id"] for r in labels if r["task"] == "read" and r["lang"] == k.split("_")[1]]
        measures = defaultdict(dict)
        for mode in METHODS:
            table = buckets[k, mode]
            expected = summary[k]["scores"][mode]
            assert len(table) == expected["n"] == len(units) * 2
            measures["exact"][mode] = [(table[i, 0]["exact"] + table[i, 1]["exact"]) / 2 for i in units]
            measures["both"][mode] = [table[i, 0]["exact"] * table[i, 1]["exact"] for i in units]
            measures["f1"][mode] = [(table[i, 0]["f1"] + table[i, 1]["f1"]) / 2 for i in units]
            assert expected["exact"] == sum(measures["exact"][mode]) * 2 and expected["both"] == sum(
                measures["both"][mode]
            )
            assert sum(r["eos"] for r in table.values()) == expected["eos"]
            prior.audit.compare(sum(measures["f1"][mode]) / len(units), expected["f1"], err)
        for metric, arrays in measures.items():
            count += compare(summary[k][metric], arrays, err)
    return count


def individual(results):
    deck = out.earlier
    gold = np.fromfile(deck.FILES / "dev.u16", dtype="<u2")
    locations = np.load(deck.FILES / "dev.npy", allow_pickle=False)
    assert len(gold) == 1738284
    with np.load(deck.COSTS, allow_pickle=False) as then, np.load(
        out.ROOT / "single.npz", allow_pickle=False
    ) as now:
        for mode in METHODS[1:]:
            data = then["field_pred"] if mode == "field" else now[mode]
            target = results[mode]
            valid = data != deck.UNK
            right = valid & (gold == data)
            assert target["n"] == len(data) == len(gold) and target["readable"] == int(valid.sum())
            assert target["correct"] == int(right.sum())
            assert target["complete"] == sum(
                np.all(right[i : i + n])
                for i, n in zip(map(int, locations["offset"]), map(int, locations["n"]))
            )
            assert target["replay_change"] == int((data != now[mode]).sum())
    return 3 * len(gold)


def choose(documents, questions, letters):
    values = documents["additional"]["paired"]
    accepted = {}

    def gain(k):
        return values["saved"][k]["limits"][0] > 0

    for k in ("cuts", "tone"):
        accepted[k] = (
            gain(k + "_vs_field")
            and values["readers"][k]["edits"] <= values["readers"]["field"]["edits"] / 2
            and letters[k]["correct"] >= letters["field"]["correct"] - 0.005 * 1738284
        )
    best = None
    if accepted["cuts"]:
        best = "cuts"
    if accepted["tone"] and (best is None or gain("tone_vs_cuts")):
        best = "tone"
    line = "line"
    if best:
        key = best + "_vs_line"
        if (
            gain(key)
            and min(questions["noisy_" + k]["exact"][key]["limits"][0] for k in ["en", "zh"]) > 0
        ):
            line = best
    return accepted, best, line


def main(frozen, pin):
    group = cpu()
    start = perf_counter()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if not __debug__ or RECEIPT.exists() or not pin or sha(grade.OUT) != pin:
        raise ValueError("Require separate grading receipt")
    result = read(grade.OUT)
    assert result["stamp"] == frozen and result["script"] == sha(grade.HERE)
    assert result["files"] == {k.name: sha(k) for k in grade.ROOT.iterdir()}
    sig, asked, previous, extra, replies = out.verify(frozen)
    refs, articles, _ = grade.references(sig, asked, extra)
    codec, joint = out.flow.old.lexicon()
    paper = print_proof(extra, refs["additional"])
    pixels = images(replies["pages"], asked, extra, previous, joint)
    trace = questions(asked, replies, codec, joint)
    drift = []
    grades = {k: out.flow.load(grade.ROOT, result["files"], k) for k in ("answers", "reading")}
    draws = documents(replies["pages"], refs, previous, grades["reading"], result["documents"], drift)
    draws += answers(articles, previous, replies, grades["answers"], result["questions"], drift)
    letters = individual(result["separate"])
    gates = choose(result["documents"], result["questions"], result["separate"])
    assert gates == tuple(result["decision"][k] for k in ["passes", "permitted", "continuous"])
    assert draws == 105
    report = dict(
        script=sha(HERE),
        result=pin,
        freeze=frozen,
        paper=paper,
        ink=pixels,
        questions=trace,
        letters=letters,
        scored={k: len(v) for k, v in grades.items()},
        intervals=draws,
        largest_error=max(drift),
        decision=gates,
        cost=receipt(group, start),
    )
    write(RECEIPT, report)
    print(sha(RECEIPT), report, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
