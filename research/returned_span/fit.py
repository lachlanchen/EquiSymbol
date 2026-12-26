"""Regress complete surface availability on an unmodified prompt, without answer access at inference."""

from collections import Counter, defaultdict
from time import perf_counter
import sys

import numpy as np
import torch
from safetensors.torch import save

from equisymbol.visual_dialogue import returned_span as p, writing_span as span, surface
from research.visual_dialogue import common as c, corpus, prepare
from research.ink_prediction import study as old
from research.writing_span import study as ws, fit as previous
from . import study as s


def render(text, painter, alphabet):
    data = text.encode("utf-8")
    strip = painter.render(data)
    if painter.bytes(strip) != data:
        raise ValueError("Glyph stream changed the training surface")
    return tuple(
        alphabet.setdefault((g.width, g.height, g.rgba), len(alphabet))
        for g in strip.cells
    )


def labels(page, target, printed, short):
    if not target:
        raise ValueError("Empty target")
    if not printed:
        return False, False
    if page is None:
        return short, short
    n = len(target)
    inventory = Counter(target) <= Counter(page)
    ordered = inventory and any(
        page[i] == target[0] and page[i : i + n] == target
        for i in range(len(page) - n + 1)
    )
    return ordered, inventory


def verify(page, target, printed, short):
    if not printed or page is None:
        return (bool(printed and short),) * 2

    # One physical cell maps to one code point, even for UTF-8 byte fragments.
    def encode(cells):
        return "".join(map(chr, cells))

    x, y = encode(page), encode(target)
    return (y in x, all(y.count(k) <= x.count(k) for k in set(y)))


def response(turns, original):
    raw = corpus.training(old.TRAIN)
    observations = list(c.consume(ws.W / "fit.jsonl.gz", original["ledger"]))
    painter = surface.partner().joint.alphabet.spelling
    alpha = {}
    rows = []
    summary = defaultdict(Counter)
    for j, (v, prior, item) in enumerate(zip(raw, observations, turns, strict=True)):
        assert prior["index"] == item["row"] == j and prior["printed"] == bool(
            v["picture"]
        )
        target = render(v["answer"], painter, alpha)
        assert (
            len(target) == prior["cells"]
            and prior["hash"] == painter.render(v["answer"].encode()).fingerprint
        )
        page = render(v["page"], painter, alpha) if "page" in v else None
        args = page, target, prior["printed"], prior["one"]
        a, b = labels(*args)
        assert (a, b) == verify(*args) and (not a or b)
        summary[v["task"]].update(
            cases=1,
            printed=int(prior["printed"]),
            ordered=int(a),
            inventory=int(b),
            without_page=int(page is None),
            cells=0 if page is None else len(page),
            changes_from_line=int(a != (prior["printed"] and prior["one"])),
        )
        rows.append(
            dict(
                index=j,
                activation=prior["activation"],
                ordered=a,
                inventory=b,
                fallback=page is None,
                printed=prior["printed"],
                line=prior["line"],
            )
        )
    assert len(rows) == 32768
    y = np.asarray([[v[k] for k in p.FORECASTS] for v in rows], dtype=np.float64)
    return (
        rows,
        y,
        dict(
            count=len(rows),
            shapes=len(alpha),
            by_task=dict(summary),
            positives=dict(zip(p.FORECASTS, map(int, y.sum(0)))),
            differing=int(np.sum(y[:, 0] != y[:, 1])),
        ),
    )


def main(pin):
    t = s.begin("fit")
    if pin != s.ORIGINAL:
        raise ValueError("Different initial study")
    earlier = ws.read("recount", pin)
    result = ws.read("result", earlier["result"])
    line = ws.read("fit", result["fit"])
    spec = old.read("prefix", line["prefix"])
    assert (
        earlier["passed"]
        and result["decision"]["exact_reuse"]
        and line["training"] == old.TRAIN
    )
    bound = line["bindings"] | s.bind(
        s.R / "fit.py",
        ws.path("recount"),
        ws.path("result"),
        ws.path("fit"),
        ws.R / "fit.py",
    )
    with prepare.Planes("fit", old.FIT) as cache:
        log, y, stats = response(cache.turns, line)
        print("labels", stats, flush=True)
        x = previous.design(cache.turns, spec)
    for j, u in enumerate(log):
        assert u["activation"] == c.digest(x[j].view(torch.uint8).numpy().tobytes())
    start = perf_counter()
    w, metrics, q = previous.ridge(x.float().numpy(), y)
    clock = perf_counter() - start
    metrics = dict(zip(p.FORECASTS, (metrics[k] for k in span.FORECASTS), strict=True))
    scores = torch.cat([span.scores(x, v[None]) for v in w], dim=1).numpy()
    assert np.allclose(q, scores, rtol=0, atol=1e-9) and np.array_equal(
        q > 0.5, scores > 0.5
    )
    for j, r in enumerate(log):
        r["estimates"] = {
            k: float(v) for k, v in zip(p.FORECASTS, scores[j], strict=True)
        }
    files = {}
    for k, v in zip(p.FORECASTS, w, strict=True):
        raw = save({k: v.clone()})
        files[k] = c.install(s.trained(k), lambda f: f.write(raw))
        assert torch.equal(p.read(k, files[k]), v)
    ledger = c.rows(s.W / "fit.jsonl.gz", log)
    chosen = Counter(
        "both" if a and b else "ordered" if a else "inventory" if b else "neither"
        for a, b in scores > 0.5
    )
    changes = int(
        np.sum((scores[:, 0] > 0.5) != np.array([r["line"] > 0.5 for r in log]))
    )
    s.publish(
        "fit",
        t,
        bound,
        previous=pin,
        previous_fit=result["fit"],
        files=files,
        **{
            key: line[key]
            for key in (
                "plane",
                "plane_sha256",
                "prefix",
                "frozen",
                "training",
                "parameters",
                "adaptive",
            )
        },
        metrics=metrics,
        labels=stats,
        choices=chosen,
        changed_vs_line=changes,
        solve_s=clock,
        ledger=ledger,
        bytes={k: s.trained(k).stat().st_size for k in files},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
