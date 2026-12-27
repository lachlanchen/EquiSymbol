"""Direct photographed FIT queries and repeatable restoration of both updates."""

import sys
from zipfile import ZipFile
import torch
from equisymbol.visual_dialogue import (
    field_alphabet as m,
    field_reader,
    inline,
    volume,
)
from research.inline_glyphs import choose, prepare as fit, traces
from research.ink_prediction import learner
from research.visual_dialogue import common as c, blocks, prepare, learn as base
from research.reading_field import study as d
from research.reading_rotation import precision
from research.page_alphabet import project, replay as prior, learn, prefix as stored
from equisymbol.visual_dialogue import library, prompt
from . import packets, study as s, project as supervision


def restore(net, proc, mode, spec):
    assert spec["mode"] == mode
    writer = field_reader.Writer.restore(
        net, proc, s.weights(mode), spec["weights"], mode
    )
    assert base.digest(writer.model.state_dict()) == spec["terminal"]
    assert sum(v.numel() for v in writer.model.parameters()) == spec["trainable"]
    return writer


@torch.inference_mode()
def prefix(net, proc, book, writers, corpus, cache, labels):
    spec = s.earlier.read("prefix", s.PREFIX)
    seq, stamp = project.order(cache.turns)
    assert stamp == spec["order"]
    group = seq[0][0]
    with blocks.reader(
        s.CACHE / blocks.file(0), spec["blocks"][0]["block"], 0, seq[: blocks.STRIDE]
    ) as fd:
        x, t, v, lens, rows = learn.cached(
            fd, 0, 0, group, cache.turns, net.lm_head.weight.device
        )
    paths = [labels[i]["y"][:-1] for i in group]
    # Poison every original response state and its rotary positions.
    alt, pos = x.clone(), t.clone()
    for i, a in enumerate(lens):
        alt[i, a:] = torch.nan
        pos[:, i, a:] = -1
    for w in writers.values():
        z, _ = w.codes.make(v, [r["count"] for r in rows], w.method)
        clean = m.enter(x, t, lens, paths, z)
        test = m.enter(alt, pos, lens, paths, z)
        assert all(torch.equal(a, b) for a, b in zip(clean, test, strict=True))
    row = rows[0]
    sheet = traces.supplied(book, corpus[row["index"]])
    question = cache.prompt(row).planes[1]
    bank, (states, times, begin, page, failed) = writers["ink"].prepare(
        net, proc, question, sheet
    )
    assert bank.count == row["count"]
    assert begin[0] == lens[0]
    a = begin[0]
    assert torch.equal(times[:, 0, :a], t[:, 0, :a])
    state = prior.drift(x[0, :a], states[0, :a])
    code = prior.drift(v[0], page[0])
    req = cache.prompt(row)
    actual = library.photograph(proc, sheet)
    direct = inline.query(proc, question, actual)
    diag = dict(
        state=state,
        code=code,
        page=prior.drift(req.planes[0].values, actual.values),
        same_script=direct.ids == req.ids,
        same_grid=actual.grid == req.planes[0].grid,
        n=row["count"],
        i=row["index"],
        before=a,
    )
    print("single", diag, flush=True)
    geo = list(
        c.consume(
            s.earlier.W / "geometry.jsonl.gz",
            s.earlier.read("data", spec["data"])["geometry"],
        )
    )
    pairs, geos, _ = stored.layout(cache, group, geo)
    alphabet = writers["ink"].model.frame
    old, fb = alphabet.build(x, geos, "page")
    print("cached", prior.drift(v, old), "rank", fb, flush=True)
    ref = stored.capture(net, cache, group, geo, alphabet)
    print("same batch", prior.drift(x, ref[0]), prior.drift(v, ref[2]), flush=True)
    bare, lens2, _ = prompt.batch(net.model, pairs, device=x.device, pad_to=8)
    free = m.network.encode(net.model, bare)
    fp, _ = alphabet.build(free, geos, "page")
    print(
        "same cohort, no labels",
        prior.drift(x[0, :a], free[0, :a]),
        prior.drift(v[0], fp[0]),
        flush=True,
    )
    assert diag["page"]["exact"] and diag["same_grid"] and diag["same_script"]
    assert lens == lens2 and lens == ref[3]

    def active(data):
        return torch.cat([item[:n] for item, n in zip(data, lens, strict=True)])

    clean_batch, bare_lens, _ = prompt.batch(
        net.model, pairs, device=x.device, pad_to=x.shape[1]
    )
    exact_free = m.network.encode(net.model, clean_batch)
    clean_codes, mask_rank = alphabet.build(exact_free, geos, "page")
    _, again = writers["ink"].prepare(net, proc, question, sheet)
    retained = prior.drift(active(x), active(ref[0]))
    different_batch = dict(
        **diag, within_tolerance=state["relative"] < 0.15 and code["max_abs"] < 0.01
    )
    same_shape = dict(
        retained=retained,
        all_slots=prior.drift(x, ref[0]),
        current_hidden=prior.drift(active(ref[0]), active(exact_free)),
        current_codes=prior.drift(ref[2], clean_codes),
        archived_codes=prior.drift(v, ref[2]),
        rebuild=prior.drift(v, old),
        no_answers=prior.drift(active(x), active(free)),
        no_answer_codes=prior.drift(v, fp),
        singleton=prior.drift(states, again[0]),
        single_codes=prior.drift(page, again[3]),
    )
    print("comparison", same_shape, flush=True)
    assert bare_lens == lens and exact_free.shape == x.shape
    assert all(
        same_shape[k]["exact"]
        for k in (
            "current_hidden",
            "current_codes",
            "archived_codes",
            "rebuild",
            "singleton",
            "single_codes",
        )
    )
    assert (
        retained["relative"] < 0.15 and same_shape["archived_codes"]["max_abs"] < 0.01
    )
    assert all(
        torch.equal(t[:, i, :n], clean_batch["position_ids"][:, i, :n])
        for i, n in enumerate(lens)
    )
    assert fb == mask_rank == ref[5]
    return dict(
        identical_after_erasure=True,
        same_shape=same_shape,
        training_to_singleton=different_batch,
        states=state,
        code=code,
        rank_loss=failed,
        rows=len(group),
        original_slots=len(x) * x.shape[1],
    )


def main(fixed, ink):
    precision.fixed()
    start = s.begin("replay", True)
    pins = dict(fixed=fixed, ink=ink)
    specs = {k: s.read("fit-" + k, v) for k, v in pins.items()}
    for key in ("trial", "trainable", "order", "prefix", "counts", "data"):
        assert specs["fixed"][key] == specs["ink"][key]
    bound = (
        specs["fixed"]["bindings"]
        | specs["ink"]["bindings"]
        | s.bind(
            s.path("fit-ink"),
            s.path("fit-fixed"),
            s.R / "replay.py",
            s.A / "restoration.md",
            s.R / "packets.py",
            c.M / "field_reader.py",
            s.FULL / "replay.py",
            "research/visual_dialogue/responses.py",
            "research/visual_library/ledger.py",
        )
    )
    for k, v in specs.items():
        rows = list(c.consume(s.W / f"{k}.jsonl.gz", v["ledger"]))
        assert len(rows) == 768 and sum(r["stops"] for r in rows) == 12288
    corpus = choose.source(s.REQUESTS, "fit")
    chosen = [
        next(i for i, r in enumerate(corpus) if r["pool"] == domain)
        for domain in choose.DOMAINS
    ]
    labels = supervision.data(specs["ink"]["data"])
    log = []
    seen, reopened = set(), set()
    gpu = {}
    path = s.W / "fit-checks.zip"
    with volume.library() as book, fit.Data(s.PLANES) as cache, d.restore(
        "8b", gpu
    ) as (net, proc):
        learner.classifier(net)
        prepare.address(proc)
        inline.ports().check(proc)
        writers = {k: restore(net, proc, k, v) for k, v in specs.items()}
        test = prefix(net, proc, book, writers, corpus, cache, labels)
        with ZipFile(path, "x") as z:
            for i in chosen:
                table = traces.supplied(book, corpus[i])
                for j in range(4):
                    req = cache.prompt(cache.turns[i * 4 + j])
                    bank, state = writers["ink"].prepare(
                        net, proc, req.planes[1], table
                    )
                    for k, w in writers.items():
                        shown = []
                        result = w.write(
                            net,
                            bank,
                            state,
                            before_feedback=lambda _, line: shown.append(
                                line.fingerprint
                            ),
                        )
                        assert shown == [a["surface"] for a in result.records]
                        out = packets.archive(z, seen, bank, result)
                        log.append(dict(i=i, j=j, mode=k, reply=out))
        with ZipFile(path) as z:
            for rec in log:
                table = traces.supplied(book, corpus[rec["i"]])
                packets.replay(z, reopened, m.Bank.open(table), rec["reply"])
    assert len(log) == 16 and seen == reopened
    s.publish(
        "replay",
        start,
        bound,
        checks=len(log),
        packets=len(seen),
        prefix=test,
        archive=c.sha(path),
        log=c.rows(s.W / "fit-checks.jsonl.gz", log),
        gpu=gpu,
        fits=pins,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
