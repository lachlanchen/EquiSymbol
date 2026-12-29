"""Independently check local and global winners, then emit and read native answer bytes."""

from collections import Counter
from math import isfinite
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
from equisymbol.ink_span.interval import interval
from research.reading_navigation import passages, seal as old
from research.reading_on import release
from . import panels, study as s
from .study import c, nav

SHARED = [
    s.R / "seal.py",
    s.R / "panels.py",
    "equisymbol/ink_span/interval.py",
    nav.R / "seal.py",
    nav.R / "passages.py",
    *release.INTERNAL,
]


def verify(table, keep):
    left, right = table.astype(float).T
    i, j, m = interval(left, right, 128)
    assert i == keep["start"] and j == keep["end"] and m == keep["raw"]
    # Check probability by summing unnormalized endpoint masses at each length.
    width = min(len(left), 128)
    end = np.pad(right, (0, width - 1), constant_values=-np.inf)
    possible = np.lib.stride_tricks.sliding_window_view(end, width)
    total = np.exp(left[:, None] + possible - m).sum()
    diff = abs(-np.log(total) - keep["certain"])
    assert diff < 2e-11 and np.isfinite(keep["estimates"]).all()
    assert keep["estimates"][0] == keep["chosen"]
    return float(diff)


def decide(table, kind):
    best = max(range(len(table)), key=lambda i: table[i][kind])
    item = table[best]
    return dict(page=best, start=item["start"], end=item["end"], score=item[kind])


def pictures(stream, answers, files):
    catalog = []
    members = set()
    with ZipFile(stream, "w") as archive:
        for i, (key, ink) in enumerate(answers.items()):
            eqg, png, boxes = release.emit(ink)
            assert release.check_surface(eqg, png, boxes) == ink
            pair = dict(display=key, boxes=boxes, eqg=c.digest(eqg), png=c.digest(png))
            for ext, blob in (("eqg", eqg), ("png", png)):
                name = pair[ext] + "." + ext
                if name not in members:
                    archive.writestr(ZipInfo(name), blob)
                    members.add(name)
            catalog.append(pair)
            if i % 1000 == 0:
                print("images", i, flush=True)
    files["records.gz"] = c.rows(s.W / "records.gz", catalog)
    return len(members)


def checked(corpus, output):
    for key in output["files"]:
        s.file(output, key)
    trace = s.rows(output, "rank.gz")
    choices = s.rows(output, "issued.gz")

    def array(key):
        return np.load(s.W / key, allow_pickle=False, mmap_mode="r")

    edges = array("endpoints.npy")
    scorer = array("navigation.npy")
    bias = array("prior_width.npy")
    drift, naverr = 0.0, 0.0
    one = Counter(calls=0, changed=0, mismatch=0)
    total = Counter()
    packets = {}
    original = 0
    position = 0
    for q, predicted, record in zip(corpus.items, trace, choices, strict=True):
        assert all(record[k] == v for k, v in corpus.confirmation(q).items())
        assert all(predicted[k] == v for k, v in q.receipt().items())
        for tag, query in (("options", q.question), ("swap", q.other)):
            similarity = passages.overlap(query)
            for p, loc in zip(q.pages, predicted[tag], strict=True):
                assert loc["overlap"] == similarity(p)
                tf = edges[position : position + len(p)]
                drift = max(drift, verify(tf, loc))
                position += len(p)
        ideal = {
            v: decide(predicted["options"], v)
            for v in ("chosen", "raw", "certain", "overlap")
        }
        ideal["exchange"] = decide(predicted["swap"], "chosen")
        if q.reference is not None:
            row = predicted["options"][q.reference]
            single = predicted["single"]
            other = predicted["native"]
            one["calls"] += 1
            keys = ("start", "end")
            one["changed"] += int(any(row[k] != single[k] for k in keys))
            one["mismatch"] += int(any(single[k] != other[k] for k in keys))
            for tag, datum in (("alone", single), ("original", other)):
                ideal[tag] = dict(
                    page=q.reference,
                    score=datum["raw" if tag == "alone" else "score"],
                    start=datum["start"],
                    end=datum["end"],
                )
        windows, offsets = q.navigation()
        assert predicted["previous"]["pages"] == len(windows)
        choice = predicted["previous"]["location"]
        sample = scorer[original : original + len(windows)]
        naverr = max(
            naverr,
            old.recompute(sample, bias, np.asarray(list(map(len, windows))), choice),
        )
        original += len(windows)
        page, a = offsets[choice["window"]]
        ideal["navigate"] = dict(
            page=page,
            start=a + choice["start"],
            end=a + choice["end"],
            score=choice["log_joint"],
        )
        assert set(record["picks"]) == set(ideal)
        for method, address in ideal.items():
            answer = record["picks"][method]
            assert isfinite(address["score"])
            assert len(q.source(address)) <= (48 if method == "navigate" else 128)
            ink = corpus.ink(q.source(address))
            digest = c.digest(ink)
            total["marks"] += len(ink) // 128
            total["issued"] += 1
            assert answer == dict(address, display=digest, stop="interval")
            assert packets.setdefault(digest, ink) == ink
    assert original == len(scorer) and position == len(edges)
    assert one["calls"] == 192 and total["issued"] == output["answers"]
    return packets, dict(
        naverr=naverr,
        certainty_error=drift,
        original=one,
        counts=total,
        positions=len(edges),
        old_windows=original,
    )


def replay(catalog):
    symbols = {}
    with ZipFile(s.file(catalog, "answers.zip")) as z:
        assert len(set(z.namelist())) == len(z.namelist()) == catalog["members"]
        for rec in s.rows(catalog, "records.gz"):
            ink = release.archive(z, rec)
            key = c.digest(ink)
            assert key == rec["display"] and key not in symbols
            symbols[key] = ink
    assert len(symbols) == catalog["distinct"]
    return symbols


def main(pin):
    t, b = s.begin("seal", s.path("write"), *SHARED)
    output = s.read("write", pin)
    model = s.read("fit", output["fit"])
    assert model["reserve"] == output["reserve"]
    corpus = panels.Corpus(model["reserve"])
    images, stats = checked(corpus, output)
    files = {}

    def emit(fd):
        stats["members"] = pictures(fd, images, files)

    files["answers.zip"] = c.install(s.W / "answers.zip", emit)
    stats["distinct"] = len(images)
    assert images == replay(dict(files=files, **stats))
    s.publish(
        "seal",
        t,
        b,
        files=files,
        write=pin,
        reserve=model["reserve"],
        **stats,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
