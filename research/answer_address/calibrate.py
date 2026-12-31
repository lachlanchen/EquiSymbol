"""Use only the calibration pages reserved in the training collections."""

import math
import sys
import numpy as np
import torch
from safetensors.torch import load_file
from equisymbol import bilingual_reader, responsive_page as live
from equisymbol import paragraph_reader as visual
from research.reading_windows import calibrate as previous
from . import learning as fit, study as s
from .study import c, articles


def dependencies():
    return [
        *fit.dependencies(),
        s.R / "calibrate.py",
        articles.R / "calibrate.py",
        *[s.path(k) for k in s.ARMS],
        "equisymbol/responsive_page.py",
        "equisymbol/paragraph_reader.py",
        "equisymbol/bilingual_reader.py",
        "equisymbol/direct_reader.py",
        "equisymbol/mark_sheet.py",
        "equisymbol/turn_reader.py",
        "equisymbol/page_reflow.py",
        "equisymbol/continuous_page.py",
        "equisymbol/geometry_system.py",
        "equisymbol/visual_features.py",
        "equisymbol/visible_reply.py",
        "equisymbol/window_system.py",
        "radial/ilm/tokens.py",
        "radial/stream_folio.py",
        "radial/stream_unlabelled_reader.py",
        bilingual_reader.INDEX,
    ]


def cutoff(table):
    assert np.isfinite(table).all()
    scores, language, hit, absent, truth = table.T
    pooled = previous.threshold(scores, hit, absent)
    chosen = []
    for j in (0, 1):
        select = language == j
        try:
            own = previous.threshold(scores[select], hit[select], absent[select])
            chosen.append(dict(own, pooled=False))
        except ValueError:
            chosen.append(dict(pooled, pooled=True))
    return dict(
        cuts=[v["cutoff"] for v in chosen],
        pooled=pooled,
        bins=chosen,
        script_correct=int((language == truth).sum()),
        calibrated=len(table),
    )


def manifest(k, doc, fit_pin, scale):
    basis, _ = bilingual_reader.assets()
    source = doc["files"][k + ".safetensors"]
    path = s.file(doc, k + ".safetensors")
    names = {**basis["parts"], "state": str(path)}
    files = {f: basis["files"][f] for j, f in names.items() if j != "state"}
    files[str(path)] = dict(sha256=source, bytes=path.stat().st_size)
    return dict(
        format="EquiSymbol/Response/1",
        policy=k,
        parts=names,
        files=files,
        trainable=doc["parameters"]["all"],
        fit=fit_pin,
        cuts=scale["cuts"],
        bytes=sum(y["bytes"] for y in files.values()),
    )


@torch.inference_mode()
def observe(net, data):
    records = np.full((data.n, 5), np.nan, dtype="f8")
    for step in data.plan(0):
        args, (_, values, *_) = data.packet(step)
        state = net(*args)
        results = live.forecasts(state, args[2])
        for i, raw, v in zip(
            step.documents, results, values.cpu().tolist(), strict=True
        ):
            assert np.isnan(records[i]).all()
            lo, count, script, q, n = data.pages[i].tolist()
            output, odds, lang = raw
            d = visual.distribution(q, n, output)
            decision = live.decide(d, v[: len(output[-1][1])], odds, lang, (0, 0))
            labels = data.labels[lo : lo + count]
            hit = decision.best.kind == 0 and output[1] in labels[output[0]]
            records[i] = [
                decision.log_odds,
                lang,
                float(hit),
                float(labels.max() < 0),
                script,
            ]
    assert data.n == 4195 and np.isfinite(records).all()
    return records


def main(*pins):
    assert __debug__
    clock, b = s.begin("calibration", *dependencies(), gpu=True)
    board = s.energy.energy()
    torch.set_float32_matmul_precision("highest")
    fits = {}
    settings = {}
    files = {}
    signatures = []
    for k, pin in zip(s.ARMS, pins, strict=True):
        state = s.read(k, pin)
        assert state["previous"] == list(fits.values()) and state["verified"]
        signatures.append((state["preflight"], state["course"], state["initial"]))
        assert len(set(signatures)) == 1
        if not fits:
            source = s.read("course", state["course"])
            present = articles.read("course", s.LESSONS)
            study = fit.Books(present, source, "calibrate")
        net = fit.initial(k, "cpu")
        net.load_state_dict(
            load_file(str(s.file(state, k + ".safetensors"))), strict=True
        )
        assert fit.old.signature(net) == state["terminal"]
        tab = observe(net.eval().requires_grad_(False).cuda(), study)
        del net
        name = k + "-table.npy"
        files[name] = c.install(
            s.W / name, lambda f: np.save(f, tab, allow_pickle=False)
        )
        result = cutoff(tab)
        name = k + ".json"
        release = manifest(k, state, pin, result)
        files[name] = c.save(s.W / name, release)
        doc, _ = live.assets(s.W / name, files[name])
        assert doc == release and all(math.isfinite(t) for t in result["cuts"])
        settings[k] = result
        fits[k] = pin
        print(k, result["cuts"], flush=True)
    s.finish(
        "calibration",
        clock,
        b,
        board=board,
        files=files,
        fits=fits,
        scales=settings,
        course=signatures[0][1],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
