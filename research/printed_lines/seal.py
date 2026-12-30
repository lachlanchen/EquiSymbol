"""Independent reread of all physical inputs, packet contents, ranks and quotations."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
from radial.stream_folio import png, Glyph, Folio
from equisymbol import article, paper_reader as p, line_capture as lc
from equisymbol.optics import press
from research.paper_on_desk import seal as earlier, emit as camera, study as ps
from . import study as s, sources
from .study import c

ORDER = (
    ("region", "new"),
    ("lines", "earlier"),
    ("lines", "new"),
    ("predict", "earlier"),
    ("predict", "new"),
)


def old():
    seal = ps.read("seal", sources.OLD_SEAL)
    assert seal["verified"] and seal["source"] == sources.OLD
    doc = ps.read("read", sources.OLD)
    assert doc["downloads"] == s.ORDER
    for key in doc["files"]:
        ps.file(doc, key)
    return doc


def catalogue(report, group):
    for arm in sources.ARMS:
        if group == "earlier" and arm == "region":
            doc = old()
            yield arm, ps.file(doc, camera.BIN), ps.rows(doc, camera.NAME)
            continue
        name, log, bin_ = sources.stage(arm, group)
        doc = s.read(name, report["freezes"][name])
        assert doc["arm"] == arm and doc["group"] == group
        assert (
            report["practice"] == doc["practice"]
            and report["downloads"] == doc["downloads"]
        )
        yield arm, s.file(doc, bin_), s.rows(doc, log)


def matrix(buf, n, image, register, separator):
    assert len(buf) == 24 * n
    arr = np.frombuffer(buf, "<i4").reshape(n, 6)
    x, y, r, b, k, t = arr.T
    assert np.all(
        (x >= 0)
        & (x < r)
        & (r <= image.width)
        & (y >= 0)
        & (y < b)
        & (b <= image.height)
    )
    assert np.all((k >= -1) & (k < len(register)))
    assert np.all((t == 0) | ((t == 1) & (k == 0))) and (separator or not t.any())
    if t.any():
        assert all(x > 0 and x < n - 1 for x in np.flatnonzero(t))
    return arr.tolist()


def replay(doc, path, read, kind, register, counts):
    if kind == "region":
        return earlier.replay(doc, path, read, register)
    metadata = dict(sheets=[])
    records = []
    for (address, image), reg in zip(
        p._panels(path.read_bytes(), 1, None, metadata, {}), doc["regions"], strict=True
    ):
        assert reg["field"] == address.field == len(records)
        assert (
            address.page == reg["page"] and list(address.rectangle) == reg["rectangle"]
        )
        assert address.lines == reg["lines"] and address.column == reg["column"]
        boxes = lc.intervals(image)
        expected = [i for i in range(len(boxes)) if lc.diagnostic(address, boxes, i)]
        assert expected == [r["number"] for r in reg["rows"]]
        for row in reg["rows"]:
            assert list(boxes[row["number"]]) == row["box"]
            raw = matrix(read(row["cuts"]), row["marks"], image, register, False)
            x, y, r, b = row["box"]
            if raw:
                assert raw[0][0] == x and raw[-1][2] == r
                assert all(col[1] == y and col[3] == b for col in raw)
                assert all(lft[2] == nxt[0] for lft, nxt in zip(raw, raw[1:]))
        counts["possible_lines"] += len(reg["rows"])
        counts["lines"] += len(boxes)
        if reg["error"] is not None:
            records.append(None)
            continue
        assert c.digest(png(image)) == reg["png"] and 1 <= reg["marks"] <= 4096
        cuts = matrix(read(reg["cuts"]), reg["marks"], image, register, True)
        visual = Folio(
            tuple(
                register[k] if k >= 0 else Glyph.from_image(image.crop((x, y, r, b)))
                for x, y, r, b, k, t in cuts
            )
        )
        assert article.visual.stamp(visual) == reg["ink"]
        counts["escapes"] += sum(k == -1 for x, y, r, b, k, t in cuts)
        counts["inserted"] += sum(t for x, y, r, b, k, t in cuts)
        counts["marks"] += len(cuts)
        records.append(article.Reading(visual, image, np.array(cuts, dtype="<i4")))
    assert metadata["sheets"] == doc["meta"]["sheets"]
    assert len(records) == doc["meta"]["segments"] == doc["meta"]["fields"]
    assert records.count(None) == doc["meta"]["lost"]
    assert (
        sum(len(item.visual) for item in records if item is not None)
        == doc["meta"]["marks"]
    )
    return article.Document(range(len(records)), records)


def run(report, key, kind, group, net, bank):
    doc = s.read(key, report["freezes"][key])
    assert doc["arm"] == kind and doc["group"] == group
    assert (
        doc["practice"] == report["practice"]
        and doc["downloads"] == report["downloads"]
    )
    name, log, bin_ = sources.stage(kind, group)
    register = (
        lc.symbols()[0]
        if kind != "region"
        else article.visual.paint(" ").cells + press().cells
    )
    counts = Counter()
    start = perf_counter()
    with ZipFile(s.file(doc, bin_)) as archive:
        seen = set()

        def get(k):
            data = archive.read(k)
            assert c.digest(data) == k
            seen.add(k)
            return data

        for (case, path, questions), sample in zip(
            sources.records(doc["downloads"], group), s.rows(doc, log), strict=True
        ):
            assert sample["id"] == case["id"] and sample["count"] == len(questions)
            counts["papers"] += 1
            counts["questions"] += len(questions)
            if sample["error"]:
                assert not sample["requests"] and not sample["regions"]
                assert (path is None) == (sample["error"] == "missing-download")
                continue
            if kind != "region":
                assert sample["meta"]["optics"]["weights"] == doc["weights"]
            index = replay(sample, path, get, kind, register, counts)
            counts["rendered"] += sample["meta"]["pages"]
            counts["opened"] += 1
            for q, r in zip(questions, sample["requests"], strict=True):
                earlier.verify(
                    q,
                    r,
                    index,
                    {"match": net.model, "bm25": None},
                    net,
                    get,
                    bank,
                    counts,
                )
                for trial in r.get("arms", {}).values():
                    for hit in trial["packet"]["hits"]:
                        raw = sample["regions"][hit["segment"]]
                        assert all(
                            raw[k] == hit[k]
                            for k in ("field", "page", "column", "lines", "rectangle")
                        )
            del index
            if counts["papers"] % 4 == 0:
                print(
                    name, counts["papers"], round(perf_counter() - start, 1), flush=True
                )
        assert (
            seen == set(archive.namelist())
            and len(seen) == len(archive.namelist()) == doc["entries"]
        )
    raw = doc["counts"]
    assert (
        counts["papers"] == raw["papers"] == 44
        and counts["questions"] == raw["questions"]
    )
    assert counts["opened"] == raw.get("paper_open", 0)
    assert counts["answers"] == sum(raw.get("reply/" + k, 0) for k in ("bm25", "match"))
    if kind != "region":
        assert all(
            counts[k] == raw.get(k, 0) for k in ("marks", "possible_lines", "lines")
        )
    return dict(seconds=perf_counter() - start, counts=dict(counts))


def main(pre, download, *runs):
    ids = {
        sources.freeze_name(a, g): pin for (a, g), pin in zip(ORDER, runs, strict=True)
    }
    t, b = s.begin(
        "seal",
        *sources.sources(),
        ps.R / "seal.py",
        ps.R / "emit.py",
        "research/turn_memory/seal.py",
        s.R / "seal.py",
        c.check(s.path("practice"), pre),
        c.check(s.path("downloads"), download),
        *[c.check(s.path(k), h) for k, h in ids.items()],
    )
    prior = old()
    assert prior["counts"]["papers"] == 44 and prior["counts"]["questions"] == 148
    net = p.Reader(
        None,
        article.decode(
            c.HOME / "scientific-reading/match.safetensors", p.MATCH, dual=False
        ),
    )
    bank = c.read(c.HOME / "marked-evidence/root/reader.json", p.ROOT)["weights"][
        "bank"
    ]
    report = dict(freezes=ids, practice=pre, downloads=download)
    matched = {}
    for arm, group in ORDER:
        k = sources.freeze_name(arm, group)
        matched[k] = run(report, k, arm, group, net, bank)
    assert sum(v["counts"]["questions"] for v in matched.values()) + 148 == 3 * 297
    s.finish(
        "seal", t, b, **report, checked=matched, old=sources.OLD_SEAL, verified=True
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
