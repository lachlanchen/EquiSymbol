"""Replay the optional public ink reader against two previously emitted GPU records."""

from __future__ import annotations

from time import perf_counter
from zipfile import ZipFile
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np

from equisymbol.exchange import exchange, FILE, SHA256
from research import check_external_drawing as prior
from research.ilm_biography_data import check, write, sha

ROOT = prior.one.PUBLIC / "cpu"
SOURCE = {
    "external": (
        "6b0945119454d7854c74a07b5e7f7392e5813c613571d7f48b0fe0059168bfb4",
        "ef6af145c7fc5d10fa0f74f6d9e033178d091c25edceba95ccca7585190c7ae0",
    ),
    "drop": (
        "352ae2496923d22af5755de6799e390a873482aaa4198bb952cb616c0d5fbeff",
        "7c3504985b72658ccc14dbb1d890a46e0a39ce615ab464bdf4199e65892e818f",
    ),
}
MODULES = (
    "equisymbol/exchange.py",
    "radial/ilm/language.py",
    "radial/ilm/workbench.py",
    "radial/ilm/weights.py",
    "radial/stream_folio.py",
    "radial/stream_scroll.py",
    "radial/stream_glance_cpu.py",
    "radial/stream_glance_cpu.cpp",
    "radial/stream_thumbnail.cpp",
    "radial/continuous_page.py",
    "research/compare_external_cpu.py",
    "research/check_external_drawing.py",
)


def rows(key, model):
    data, report, folder, answers = prior.verified(key, *SOURCE[key])
    seen = data.inputs(report["bindings"]["inputs"])
    timings = []
    max_diff = 0.0
    max_matching = 0.0
    glyphs = positions = pixels = endings = exact = 0
    with ZipFile(folder / "answers.zip") as orig, (folder / "worst.logits").open("rb") as logits:
        for row, (spec, q, p) in zip(answers, seen, strict=True):
            check(row == spec | dict(arms=row["arms"], scores=row["scores"]), "order")
            item = row["arms"]["worst"]
            raw = logits.read(len(p) * 96 * 4)
            check(sha256(raw).hexdigest() == row["scores"]["worst"], "GPU band")
            gpu = np.frombuffer(raw, "<f4").reshape(len(p), 96)
            check(
                np.unravel_index(gpu.argmax(), gpu.shape) == (item["left"], item["length"] - 1),
                "GPU winner",
            )
            start = perf_counter()
            pred = model.read(q, p)
            timings.append(perf_counter() - start)
            idx = tuple(x["position"] for x in pred.origin)
            check(pred.projection.cells == (None,) * len(pred.visual), "no projection")
            ref = prior.prev.grade.picture(orig.read(item["rgba"]))
            same_pos = idx == tuple(range(item["left"], item["right"]))
            same_ink = pred.visual == ref and pred.visual.fingerprint == item["sha256"]
            same_stop = pred.stop == item["stop"] == "edge"
            positions += int(same_pos)
            pixels += int(same_ink)
            endings += int(same_stop)
            exact += int(same_pos and same_ink and same_stop)
            glyphs += len(pred.visual)
            max_diff = max(max_diff, abs(pred.score - float(gpu.max())))
            max_matching = max(max_matching, abs(pred.score - float(gpu[idx[0], len(idx) - 1])))
        check(not logits.read(1) and len(timings) == report["requests"], "coverage")
    return dict(
        n=len(timings),
        total_seconds=sum(timings),
        median_ms=1000 * float(np.median(timings)),
        p95_ms=1000 * float(np.percentile(timings, 95)),
        first_ms=timings[0] * 1000,
        positions=positions,
        ink=pixels,
        ends=endings,
        exact=exact,
        glyphs=glyphs,
        max_delta=max_diff,
        max_delta_at_cpu_choice=max_matching,
    )


def main(pin):
    t = perf_counter()
    group = prior.prev.cpu()
    out = ROOT / "result.json"
    check(sha(ROOT / "protocol.md") == pin and not out.exists() and __debug__, "scope")
    check(sha(FILE) == SHA256, "exchange model")
    bindings = {s: sha(Path(s)) for s in MODULES}
    tick = perf_counter()
    model = exchange()
    restore = perf_counter() - tick
    totals = {k: rows(k, model) for k in SOURCE}
    check(
        sum(r["n"] for r in totals.values()) == 4608
        and all(sha(Path(s)) == v for s, v in bindings.items()),
        "scope",
    )
    results = dict(
        protocol=pin,
        code=bindings,
        weight=SHA256,
        original=SOURCE,
        readers=totals,
        restore=restore,
        parity=all(r["n"] == r["exact"] for r in totals.values()),
        cost=prior.prev.receipt(group, t),
    )
    write(out, results)
    print(sha(out), totals, results["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
