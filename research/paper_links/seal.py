"""Check every original bitmap, glyph boundary, intervention, rank and answer before evaluation."""

import math
import sys
from collections import Counter
from zipfile import ZipFile
import numpy as np
import torch
from radial.stream_folio import png, Glyph, Folio
from equisymbol import (
    article,
    paper_reader as p,
    long_paper as volume,
    line_capture as lc,
    paper_search as app,
)
from research.paper_on_desk.seal import tape
from research.printed_lines.seal import matrix
from . import study as s, emit
from .study import c


def replay(sample, path, fetch, alphabet, counts):
    meta = sample["meta"]
    info = dict(sheets=[])
    items = []
    data = volume.library.source(path.read_bytes())
    with volume.library.pdf(data) as doc:
        pages = len(doc)
        assert pages == meta["pages"] == len(meta["sheets"])
    store = volume.Archive(data)
    assert meta["optics"] == dict(weights=app.LINE, scheme="lines")
    for (addr, view), entry in zip(
        volume.panels(data, 1, pages, info, store), sample["regions"], strict=True
    ):
        assert (
            len(items) == addr.field == entry["field"]
            and entry["offset"] == addr.offset
        )
        assert addr.page == entry["page"] and list(addr.rectangle) == entry["rectangle"]
        assert entry["column"] == addr.column and entry["lines"] == addr.lines
        if entry["error"] is not None:
            assert not {"marks", "cuts", "ink", "png"}.intersection(entry)
            items.append(None)
            continue
        assert 1 <= entry["marks"] <= 4096 and c.digest(png(view)) == entry["png"]
        bounds = matrix(fetch(entry["cuts"]), entry["marks"], view, alphabet, True)
        ink = Folio(
            tuple(
                alphabet[k] if k >= 0 else Glyph.from_image(view.crop((x, y, r, b)))
                for x, y, r, b, k, t in bounds
            )
        )
        assert article.visual.stamp(ink) == entry["ink"]
        items.append(article.Reading(ink, view, np.asarray(bounds, dtype="<i4")))
        counts["outside_alphabet"] += sum(k < 0 for x, y, r, b, k, t in bounds)
        counts["line_breaks"] += sum(t for x, y, r, b, k, t in bounds)
    assert info["sheets"] == meta["sheets"]
    assert len(items) == meta["fields"] == meta["segments"]
    assert sum(z is None for z in items) == meta["lost"]
    assert sum(len(z.visual) for z in items if z is not None) == meta["marks"]
    for k in ("pages", "fields", "lost", "marks"):
        counts[k] += meta[k]
    return article.Document(range(len(items)), items)


@torch.inference_mode()
def check_scores(pair, original, fit, cells, obs, fetch, tally):
    # Recalculate with the two independently restored MLPs, never via all_scores.
    local = np.zeros(len(pair), bool)
    erased = pair.copy()
    for j in (*range(15), 39):
        local |= pair[:, j] != 0
        erased[:, j] = 0
    assert fetch(obs["direct"]) == local.astype("u1").tobytes()

    def forward(net, grid):
        values = torch.from_numpy(grid.copy())
        values[..., 0] *= 0.2
        for layer in net.local:
            values = layer(values)
        return values.squeeze(-1).numpy()

    root = forward(original, pair)
    plain = forward(fit, pair)
    erase = root - forward(original, erased)
    touched, removed = plain, forward(fit, erased)
    erase[~local] = 0
    removed[~local] = touched[~local]
    scores = dict(
        match=root,
        link=touched - removed,
        erase=erase,
        plain=plain,
        length=np.asarray(
            [float(v) + math.log(max(1, n)) for n, v in zip(cells, root, strict=True)],
            dtype=np.float64,
        ),
        bm25=pair[:, 0],
    )
    assert set(scores) == set(obs["arms"])
    for arm in scores:
        v = np.frombuffer(fetch(obs["arms"][arm]["values"]), "<f8")
        assert v.shape == scores[arm].shape and np.isfinite(v).all()
        if arm == "length":
            np.testing.assert_allclose(v, scores[arm], rtol=0, atol=1e-12)
        else:
            np.testing.assert_array_equal(v, scores[arm])
        if arm == "link":
            assert not v[~local].any()
        tally["scores"] += len(v)
        scores[arm] = v
    return scores


def verify(
    view, regions, order, obs, prompt, method, identity, source, fetch, bank, counts
):
    pack = obs["packet"]
    assert pack["hashes"] and pack["reader"] == p.ROOT and pack["method"] == method
    assert pack["model"] == identity and pack["candidates"] == len(order) > 0
    assert pack["document"] == source
    for code in set(pack["hashes"].values()):
        fetch(code)
    assert tape(pack["question"], fetch) == prompt.visual
    for rank, (j, row) in enumerate(zip(order[:5], pack["hits"], strict=True), 1):
        assert row["rank"] == rank and row["segment"] == j == row["field"]
        assert row["score"] == obs["order"][rank - 1]["score"]
        assert all(
            row[k] == regions[j][k]
            for k in ("page", "offset", "rectangle", "column", "lines")
        )
        field = view.sources[j]
        assert tape(row["reading"], fetch) == field.visual
        assert row["reading"]["boxes"] == field.cuts[:, :4].tolist()
        assert row["reading"]["png"] == regions[j]["png"]
        counts["hits"] += 1
    reply = pack["reply"]
    if not reply:
        assert pack["answer_error"] and "quote_on_page" not in pack
        return
    assert (
        0 < reply["probability"] <= 1.00001
        and reply["rank"] == 1
        and "answer_error" not in pack
    )
    original = tape(reply["original"], fetch)
    reading = tape(reply["proposed"], fetch)
    i, j = reply["start"], reply["end"]
    if reply["bank"] is not None:
        assert reply["source"] == "learned" and 0 <= reply["bank"] < 8
        assert reading == original and reply["proposed"]["eqg"] == bank[reply["bank"]]
        assert (
            i is None
            and j is None
            and reply["boxes"] is None
            and "quote_on_page" not in pack
        )
        counts["learned"] += 1
    else:
        top = order[0]
        field = view.sources[top]
        assert reply["source"] == "quote" and 0 <= i < j <= len(field.visual)
        bounds = field.cuts[i:j, :4].tolist()
        assert bounds == reply["boxes"] and field.visual.cells[i:j] == reading.cells
        assert (
            Folio(tuple(Glyph.from_image(field.original.crop(b)) for b in bounds))
            == original
        )
        pos = regions[top]
        page = pos["page"]
        picture = source["sheets"][page - 1]
        x0, y0 = pos["rectangle"][:2]
        assert pack["quote_on_page"] == dict(
            page=page,
            size=[picture["width"], picture["height"]],
            boxes=[[x0 + x, y0 + y, x0 + r, y0 + b] for x, y, r, b in bounds],
        )
        counts["quoted"] += 1
    counts["answer/" + method] += 1


def inspect(rec, net, fit, sample, questions, view, fetch, bank, counts):
    cells = [len(a.visual) if a else 0 for a in view.sources]
    for q, obs in zip(questions, sample["requests"], strict=True):
        assert q["key"] == obs["key"]
        try:
            prompt = net.query(q["body"])
        except ValueError:
            assert obs["error"] == "question" and not obs["arms"]
            continue
        assert (
            obs["error"] is None and article.visual.stamp(prompt.visual) == obs["ink"]
        )
        scores = check_scores(
            view.features(prompt)[0], net.model, fit, cells, obs, fetch, counts
        )
        for name, vector in scores.items():
            record = obs["arms"][name]
            order = sorted(
                map(int, np.flatnonzero(view.index.valid)),
                key=lambda j: (-vector[j], j),
            )
            assert record["order"] == [
                dict(field=j, location=j, score=float(vector[j])) for j in order
            ]
            pin = {
                "match": p.MATCH,
                "erase": p.MATCH,
                "plain": rec["weights"],
                "link": rec["weights"],
                "length": p.MATCH,
                "bm25": None,
            }[name]
            verify(
                view,
                sample["regions"],
                order,
                record,
                prompt,
                name,
                pin,
                sample["meta"],
                fetch,
                bank,
                counts,
            )
            counts["rank/" + name] += 1


def main(pin):
    t, b = s.begin(
        "seal",
        s.R / "seal.py",
        c.check(s.path("read"), pin),
        "research/printed_lines/seal.py",
        "research/paper_on_desk/seal.py",
    )
    rec = s.read("read", pin)
    fit = article.decode(*emit.models(rec["fit"]), dual=False)
    assert rec["weights"] == emit.models(rec["fit"])[1]
    net = p.Reader(
        None,
        article.decode(
            c.HOME / "scientific-reading/match.safetensors", p.MATCH, dual=False
        ),
    )
    bank = c.read(c.HOME / "marked-evidence/root/reader.json", p.ROOT)["weights"][
        "bank"
    ]
    alphabet = lc.symbols()[0]
    counts = Counter()
    touched = set()
    with ZipFile(s.file(rec, emit.PIXELS)) as pack:

        def fetch(key):
            data = pack.read(key)
            assert c.digest(data) == key
            touched.add(key)
            return data

        for (row, path, qs), sample in zip(
            emit.corpus(rec["downloads"]), s.rows(rec, emit.LOG), strict=True
        ):
            assert sample["id"] == row["id"] and sample["count"] == len(qs)
            counts.update(papers=1, questions=len(qs))
            if sample["error"]:
                assert (path is None) == (sample["error"] == "missing-download")
                assert not sample["requests"] and not sample["regions"]
                continue
            view = replay(sample, path, fetch, alphabet, counts)
            counts["opened"] += 1
            inspect(rec, net, fit, sample, qs, view, fetch, bank, counts)
            del view
            if counts["papers"] % 8 == 0:
                print(counts["papers"], counts["scores"], flush=True)
        assert (
            touched == set(pack.namelist())
            and len(touched) == len(pack.namelist()) == rec["blobs"]
        )
    assert all(counts[k] == n for k, n in rec["counts"].items())
    assert counts["questions"] == 198 and counts["papers"] == 56
    s.finish(
        "seal",
        t,
        b,
        read=pin,
        weights=rec["weights"],
        blobs=len(touched),
        counts=counts,
        verified=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
