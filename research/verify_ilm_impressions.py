"""Restore the selected encoder on CPU and recover the original unnamed ink by address."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch
from PIL import ImageOps

from radial.ilm import mark_encoder as net
from radial.ilm.impressions import mask
from radial.ilm.language import Input
from radial.stream_folio import Folio, Glyph
from research import prepare_ilm_impressions as data, train_ilm_impressions as training
from research import recount_ilm_impressions as counted
from research.stream_legend import sha, read, write

OUT = data.PUB / "serving.json"
LOCAL = data.HOME / "cpu.json"


def original(style, ids):
    source = data.Face("reference" if style in ("calibration", "transfer") else style)
    cells = []
    with (data.BANK / (style + ".u8")).open("rb") as f:
        for c in ids:
            raw = source.render(c)
            g = Glyph.from_image(ImageOps.invert(raw))
            assert g.text is None and g.suggested is None and mask(g) == f.read(1024)
            cells.append(g)
        assert not f.read(1)
    tape = Input().stream(Folio(tuple(cells)))
    assert tape.projection.text is None and len(tape.projection.holes) == len(ids)
    return tape


@torch.inference_mode()
def replay(encoder, gallery, source, query, top, gold, batch):
    assert len(query) == len(top) == len(gold)
    assert len(source) == len(gallery.positions)
    lens = Input()
    t = perf_counter()
    positions, code = net.project(encoder, query, batch=batch)
    n = len(query)
    assert tuple(range(n)) == positions
    built = perf_counter() - t
    a = perf_counter()
    similarity = code @ gallery.codes.T
    vals, at = similarity.max(1)
    similarity[torch.arange(n), at] = -torch.inf
    runner, pos = similarity.max(1)
    rank = perf_counter() - a
    # One-at-a-time is the simplest public interface. It may have a
    # different accumulation order. Keep any location differences.
    rows = []
    choices = []
    digest = sha256()
    quote = 0.0
    for i, word in enumerate(query.cells):
        one = lens.stream(word)
        a = perf_counter()
        m = gallery.match(one)
        choices.append(perf_counter() - a)
        assert m is not None
        a = perf_counter()
        r = m.reply(source)
        bound = r.copy.apply(source)
        quote += perf_counter() - a
        assert r == bound and r.origin[0]["position"] == m.position
        assert r.projection.text is None and r.visual.cells == (source.cells[m.position],)
        digest.update(int(i).to_bytes(8, "little"))
        digest.update(r.copy.packet)
        digest.update(r.visual.cells[0].rgba)
        assert 0 <= m.position < len(source)
        rows.append([m.position, m.cosine, m.runner_up])
    single = np.array(rows)
    bv = at.numpy()
    exact = top[:, 0]
    assert np.isfinite(single).all()

    def correct(x):
        return int((np.asarray(x) == gold).sum())

    error = float(np.max(np.abs(single[:, 1:] - top[:, [1, 3]])))
    summary = dict(
        n=n,
        logical_result=correct(exact),
        cpu_correct=correct(single[:, 0]),
        batch_correct=correct(bv),
        batch_equal=int((bv == exact).sum()),
        runner_equal=int((pos.numpy() == top[:, 2]).sum()),
        one_equal=int((single[:, 0] == exact).sum()),
        single_vs_batch=int((single[:, 0] == bv).sum()),
        max_score_difference=error,
        batch_drift=float(
            np.max(np.abs(np.column_stack([vals.numpy(), runner.numpy()]) - top[:, [1, 3]]))
        ),
        batch_code_seconds=built,
        batch_lookup_seconds=rank,
        single_ms=list(np.percentile(choices, [50, 95]) * 1000),
        quote_seconds=quote,
        original_outputs=digest.hexdigest(),
        original_rgba_bytes=sum(len(c.rgba) for c in query.cells),
    )
    return summary, dict(individual=rows, batch=bv.tolist(), runner_up=pos.tolist()), code


def main(pin):
    tick = perf_counter()
    root = data.cpu()
    if OUT.exists() or LOCAL.exists():
        raise FileExistsError(OUT)
    g, f, _, ids, truth = counted.review(pin)
    assert read(counted.OUT)["grade"] == pin
    name = g["decision"]["candidate"]
    file = training.MODELS / (name + ".safetensors")
    weights = f["binding"]["fits"][name]["weights"]
    t = perf_counter()
    encoder = net.load_encoder(file, weights)
    restore = perf_counter() - t
    assert sum(x.numel() for x in encoder.parameters()) == g["parameters"]["served"]
    accounting = {}
    checks = {}
    rec = {}

    def saved(label):
        return np.load(data.HOME / "blind" / (name + "." + label + ".npy"), allow_pickle=False)

    for k, labels in ids.items():
        page = original(k, labels)
        t = perf_counter()
        gallery = net.Gallery(encoder, page)
        built = perf_counter() - t
        assert tuple(range(len(page))) == gallery.positions
        err = float(np.abs(gallery.codes.numpy() - saved(k)).max())
        accounting[k] = dict(
            n=len(page),
            code_seconds=built,
            code_bytes=gallery.codes.numel() * 4,
            max_code_error=err,
            original_rgba_bytes=sum(len(c.rgba) for c in page.cells),
            fingerprint=page.fingerprint,
        )
        for style in ("long",) if k == "calibration" else data.TEST:
            gold = np.array(truth[style])
            query = original(style, [labels[i] for i in gold])
            result, choices, z = replay(encoder, gallery, page, query, saved(style + ".top"), gold, 256)
            result["max_code_error"] = float(np.abs(z.numpy() - saved(style)).max())
            assert result["logical_result"] == g["panels"][style]["methods"][name]["top1"]
            print(
                style,
                result["one_equal"],
                result["batch_equal"],
                len(query),
                result["single_ms"],
                flush=True,
            )
            rec[style] = choices
            checks[style] = result
    assert sha(file) == weights and pin == sha(counted.score.OUT)
    write(LOCAL, rec)
    cost = data.receipt(root, tick)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            grade=pin,
            recount=sha(counted.OUT),
            program=sha(Path(__file__)),
            encoder=name,
            weights=weights,
            restore_seconds=restore,
            bytes=file.stat().st_size,
            cpu_results=sha(LOCAL),
            catalogues=accounting,
            panels=checks,
            cost=cost,
        ),
    )
    print(sha(OUT), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
