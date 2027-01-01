"""Freeze a browser update. Verify separation and logit fidelity on training only."""

from pathlib import Path
import sys

import numpy as np
import torch

from equisymbol import phrase_runs, phrase_reader, visual_grid
from equisymbol.open_reading.observations import local_ink, tiles, display_order
from equisymbol.evidence_pass import bundle
from research.open_reading import reserve as r, course as original, driver as base
from . import driver, fit, study as s, sources
from .study import old, c

NOTICE = s.E / "NOTICE.txt"


def seal(model):
    parent = old.read("export", s.EXPORTED)
    raw, meta, parts = bundle.encode(model, parent, NOTICE.read_text())
    engine = bundle.js()
    files = {}
    for k, blob in [
        (bundle.DELTA, raw),
        (bundle.WORKER, engine),
        (driver.ENGINE, base.run(engine)),
    ]:
        files[k] = c.install(s.W / k, lambda f: f.write(blob))
    assert (
        files[bundle.DELTA] == meta["sha"] and files[bundle.WORKER] == parts["engine"]
    )
    return files, meta, parts


def sample(plan):
    count = {k: 0 for k in s.ORIGINS}
    for row in s.rows(plan, sources.TRAIN):
        if count[row["lang"]] >= 6:
            if all(v >= 6 for v in count.values()):
                break
            continue
        for item in row["items"]:
            yield row["p"], item["q"]
        count[row["lang"]] += 1


def typed(p, q):
    return dict(
        pageId="t" + c.digest(p),
        page=dict(kind="text", text=p),
        queryId="t" + c.digest(q),
        query=dict(kind="text", text=q),
    )


@torch.inference_mode()
def comparison(model, ask, items):
    net, base, _, _ = fit.restore()
    grid = visual_grid.Grid.load(
        old.W / r.GRID, old.read("reservation", s.PAGES)["files"][r.GRID]
    )
    trie = c.read(old.file(base, original.TRIE))
    optics = local_ink(tiles(grid))
    lex = phrase_runs.Lexicon(trie["keys"], trie["scores"])
    diagnostics = []
    keys, _ = display_order(grid)
    for p, q in items:
        actual = ask(typed(p, q))
        assert actual["status"] == "chosen"
        # The field on the wire uses normalized display glyphs. Rebuild those
        # physical coordinates rather than assuming an input string is canonical.
        q, p = actual["q"]["keys"], actual["p"]["keys"]
        sizes = np.asarray([[len(q), len(p)]], "<i4")
        seq = np.fromiter((keys[ch] for ch in q + p), "<u2")
        groups = lex.group(seq, sizes)
        m = int(groups.lengths[0])
        assert m == actual["runs"]
        field = phrase_reader.Field(
            torch.tensor(groups.words[:, :m].astype("i4")),
            torch.tensor(groups.owners[None, :].astype("i4")),
            torch.tensor(optics[seq][None]),
            torch.tensor(original.layout(seq, len(q))[None]) / 255.0,
            torch.tensor(sizes).long(),
        )
        unchanged = net(field)
        logits, t = model.propose(net, field)
        assert torch.equal(unchanged, logits) and torch.isfinite(t).all()
        first, sub = divmod(int(logits.flatten().argmax()), 96)
        first -= len(q)
        diagnostics.append(
            dict(
                runs=m,
                logit_error=abs(actual["support"] - float(t.item())),
                same=first == actual["first"] and first + 1 + sub == actual["end"],
                mass_error=abs(
                    float(logits.flatten().log_softmax(0).max()) - actual["logMass"]
                ),
            )
        )
    return diagnostics


def main(pin):
    t, b = s.begin(
        "export",
        s.R / "export.py",
        *driver.SOURCES,
        *fit.BIND,
        NOTICE,
        s.R / "sources.py",
        *[p.relative_to(Path.cwd()) for p in bundle.SOURCES],
        old.R / "driver.py",
        c.check(s.path("fit"), pin),
    )
    doc = s.read("fit", pin)
    torch.set_num_threads(1)
    model = fit.branch(doc)
    files, meta, parts = seal(model)
    plan = s.read("reservation", doc["reservation"])
    with driver.session(files, meta) as (ready, ask):
        diagnostics = comparison(model, ask, sample(plan))
    n = len(diagnostics)
    error = max(x["logit_error"] for x in diagnostics)
    same = sum(x["same"] for x in diagnostics)
    assert n >= 12 and same / n >= 0.80 and error < 0.20
    s.finish(
        "export",
        t,
        b,
        parent=s.EXPORTED,
        fit=pin,
        reservation=doc["reservation"],
        files=files,
        model=meta,
        parts=parts,
        runtime=ready,
        tests=diagnostics,
        comparisons=n,
        proposals=same,
        max_logit_difference=error,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
