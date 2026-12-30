"""Rebuild answers from raw return packets or generator IDs and check each statistic."""

from collections import defaultdict
from math import isclose
import re
import string
import sys
from zipfile import ZipFile

import numpy as np
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from . import readers, emit, grade as g, seal, study as s
from .study import c
from research.stream_camera import origin


def normal(txt):
    v = "".join(i for i in txt.lower() if i not in string.punctuation)
    return " ".join(re.sub(r"\b(?:the|an|a)\b", " ", v).split())


def plain(txt):
    return "".join(" " if t.isspace() else t for t in txt)


def check_match(ink, text, ref, picture, all_cells):
    p = normal(ink) if ink else ""
    got = f1 = physical = 0
    for row in ref:
        t = plain(row["text"])
        if not ink or not ink.strip() or not t.strip():
            continue
        q = normal(t)
        same = p == q
        got = max(got, int(same))
        u, v = p.split(), q.split()
        size = sum(min(u.count(w), v.count(w)) for w in set(u))
        if size:
            f1 = max(f1, (size * 2) / (len(u) + len(v)))
        if same and picture and all_cells:
            start = row["answer_start"]
            r = start + len(t)
            if start < 0 or not r <= len(text) or text[start:r] != t:
                continue
            outside = wanted = complete = 0
            for i, (x, y, *_) in enumerate(all_cells):
                if text[i].isspace():
                    continue
                inside = start <= i < r
                complete += inside
                if any(
                    left <= x < right and up <= y < down
                    for left, up, right, down in picture
                ):
                    wanted += inside
                    outside += not inside
            if complete and wanted * 5 >= 4 * complete and wanted >= 4 * outside:
                physical = 1
    return got, f1, physical


def check_raw(rows, report):
    docs, shapes, runs = g.cases(report["closure"])
    pictures = {d["id"]: d for d in docs}
    originals = {k: origin.original(k) for k in ("wiki", "reddit")}
    seen = 0
    for scale in s.ARMS:
        opened = runs[scale]
        if scale == "lines":
            archive = ZipFile(s.file(opened, emit.CACHE))
        else:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                readers.location(scale)[0], local_files_only=True
            )
            eos = opened["model"]["stops"]
        requests = [r for r in seal.records(opened) if r["part"] != "warm"]
        grade = sorted(
            rows, key=lambda r: (r["part"], r["position"], r["slot"], r["view"])
        )
        for k, d in zip(requests, grade, strict=True):
            a = d["arms"][scale]
            r = k["ref"]
            assert (
                all(d[f] == r[f] for f in ["id", "position", "view", "slot", "corpus"])
                and d["part"] == k["part"]
            )
            doc = pictures[r["id"]]
            source = originals[r["corpus"]][doc["document"]]["paragraphs"][
                doc["paragraph"]
            ]
            ask = source["qas"][r["slot"]]
            assert (
                c.digest(ask["id"]) == doc["identifiers"][d["slot"]]
                and d["cluster"] == doc["cluster"]
            )
            assert plain(ask["question"]) == doc["questions"][r["slot"]]
            assert a["ns"] == k["ns"] and a["stop"] == k["reply"]["stop"]
            text = None
            boxes = None
            if a["stop"] == "complete":
                decoded = Carrier.receive(
                    lexicon(), archive.read(k["reply"]["reading"])
                )
                assert not decoded.corrections
                text = None if decoded.unidentified else "".join(decoded.characters)
                if k["part"] == "intact":
                    boxes = k["trace"]["boxes"]
            elif a["stop"] in ("limit", "eos"):
                ids = k["reply"]["ids"]
                success = ids[-1] in eos
                assert (success and a["stop"] == "eos") or (
                    not success and a["stop"] == "limit" and len(ids) == 96
                )
                assert not set(eos).intersection(ids[:-1])
                raw = tokenizer.decode(
                    ids[:-1] if success else ids,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                assert raw == k["reply"]["text"] and a["decisions"] == len(ids)
                if success:
                    text = raw
            else:
                assert a["stop"] == "unavailable"
            if a["stop"] != "limit":
                assert text == k["reply"]["text"]
            assert a["marks"] == len(k["reply"]["text"] or "")
            field = plain(source["context"])
            corners = shapes[r["position"], r["view"]]["items"][0]
            assert check_match(
                text, field, ask["answers"], boxes, corners["boxes"] if corners else []
            ) == (a["exact"], a["f1"], a["physical"])
            assert (
                bool(text and text.strip() and text in docs[r["source"]]["passage"])
                == a["present"]
            )
            assert bool(text and text.strip()) == a["answered"]
            seen += 1
        if scale == "lines":
            archive.close()
        times = report["totals"][scale]
        for part in ("intact", "other"):
            selected = [r for r in requests if r["part"] == part]
            d = times[part + "_all"]
            window = opened["sessions"][part]["board"]["boundary"]
            start, stop = [item["boards"][0] for item in window]
            assert start["uuid"] == stop["uuid"]
            joules = (stop["millijoules"] - start["millijoules"]) / 1000
            assert isclose(joules, d["joules"])
            assert isclose(
                sum(r["ns"] for r in selected) / 1e9, d["seconds"], rel_tol=1e-12
            )
            assert isclose(np.median([r["ns"] for r in selected]) / 1e9, d["median"])
            assert isclose(
                np.percentile([r["ns"] for r in selected], 95) / 1e9, d["p95"]
            )
            assert d["exact"] == sum(
                y["arms"][scale]["exact"] for y in grade if y["part"] == part
            )
    return seen


def repeat(rows, r):
    cases = defaultdict(dict)
    members = {}
    for row in rows:
        i = row["position"]
        members[i] = (row["corpus"], row["cluster"])
        cases[i][row["view"], row["slot"], row["part"]] = row["arms"]
    labels = (
        "exact",
        "f1",
        "answered",
        "physical",
        "both_questions",
        "both_screens",
        "present",
        "paired",
        "seconds",
    )

    def flatten(v):
        a = v["page", 0, "intact"]
        b = v["phone", 0, "intact"]
        d = v["page", 1, "intact"]
        e = v["phone", 1, "intact"]
        alt = v["phone", 0, "other"]
        z = []
        for arm in s.ARMS:

            def mean(k):
                return sum(x[arm][k] for x in [a, b, d, e]) * 0.25

            def both(x, y):
                return int(x[arm]["exact"] and y[arm]["exact"])

            z.append(
                [
                    mean("exact"),
                    mean("f1"),
                    mean("answered"),
                    mean("physical"),
                    (both(a, d) + both(b, e)) * 0.5,
                    (both(a, b) + both(d, e)) * 0.5,
                    mean("present"),
                    b[arm]["f1"] - alt[arm]["f1"],
                    mean("ns") / 1e9,
                ]
            )
        return np.array(z)

    draw = np.random.Generator(np.random.PCG64(s.SEED))
    means = {}
    counts = {}
    for k in ("wiki", "reddit"):
        clusters = defaultdict(list)
        for i, (cohort, n) in members.items():
            if k == cohort:
                clusters[n].append(flatten(cases[i]))
        bag = [clusters[t] for t in sorted(clusters)]
        sizes = np.array(list(map(len, bag)))
        values = np.array([np.sum(v, axis=0) for v in bag])
        counts[k] = sizes.sum()
        prev = [values.sum(0) / sizes.sum()]
        for block in range(100):
            sample = draw.integers(0, len(bag), size=(100, len(bag)))
            prev.extend(values[sample].sum(1) / sizes[sample].sum(1)[:, None, None])
        means[k] = np.array(prev)
    means["all"] = (means["wiki"] + means["reddit"]) / 2
    means["all"][:, :, -1] = sum(
        means[k][:, :, -1] * n for k, n in counts.items()
    ) / sum(counts.values())
    max_drift = 0.0
    intervals = 0
    for name, m in means.items():
        for group, d in r["measurements"][name].items():
            for arm, values in d.items():
                i = s.ARMS.index(arm)
                for key, v in values.items():
                    if key == "ratio":
                        col = m[:, i, -1] / m[:, 0, -1]
                    else:
                        col = m[:, i, labels.index(key)]
                        if group == "difference":
                            col = m[:, 0, labels.index(key)] - col
                    sorted_values = np.sort(col[1:])
                    a = sorted_values[249] * 0.025 + sorted_values[250] * 0.975
                    b = sorted_values[9749] * 0.975 + sorted_values[9750] * 0.025
                    max_drift = max(
                        max_drift,
                        float(
                            max(
                                abs(a - v["lo"]),
                                abs(b - v["hi"]),
                                abs(v["value"] - col[0]),
                            )
                        ),
                    )
                    intervals += 1
    assert intervals == 129 and max_drift < 1e-8, (intervals, max_drift)
    return dict(intervals=intervals, drift=max_drift)


def main(pin):
    t, b = s.begin(
        "check", s.R / "verify.py", s.R / "grade.py", c.check(s.path("result"), pin)
    )
    report = s.read("result", pin)
    rows = list(s.rows(report, g.TABLE))
    n = check_raw(rows, report)
    meta = repeat(rows, report)
    assert len(rows) == sum(v["cases"] for v in report["census"].values()) * 5
    assert n == len(rows) * 3
    s.finish("check", t, b, result=pin, calls=n, verified=True, **meta)


if __name__ == "__main__":
    main(sys.argv[1])
