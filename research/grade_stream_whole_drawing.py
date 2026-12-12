"""Whole-bone evaluation. A missed sign scores zero and unmatched proposals still count."""

from __future__ import annotations
import time
import sys
from zipfile import ZipFile
from pathlib import Path
import numpy as np

from research.emit_stream_whole_drawing import (
    OUT,
    TEMP,
    FREEZE,
    PANELS,
    PLAN,
    bindings,
    donors,
    files,
    stamp,
    verify,
    sha,
    write,
    receipt,
    cpu,
    released,
)
from research.stream_bone_pairs import arrays, panel, take
from research.train_stream_tracing import dice
from research.grade_stream_rubbing_camera import rows, hits, REPORT, LEDGER
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_tracing import FREEZE as CROP
from research.stream_rubbings import ROOT
from radial.stream_folio import Folio

SEED = 20270123
RESULT = OUT / "result.json"
SCORES = TEMP / "scores.jsonl.gz"
ARMS = ("brush", "threshold", "exchange")


def soft(arr):
    denom = arr[..., 0] + arr[..., 1]
    return 2 * arr[..., 4:7] / denom[..., None]


def comparison(num, admitted):
    mat = num.copy()
    if admitted:
        mat[mat[:, 3] == 0, 1:] = 0
    total = mat.sum(0)
    assert total[0] > 0 and total[2] > 0
    ratio = soft(total)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = []
    for i in range(100):
        a = rng.integers(len(mat), size=(100, len(mat)))
        draws.append(soft(mat[a].sum(1)))
    ratios = np.concatenate(draws)
    delta = {
        k: dict(
            gain=float(ratio[0] - ratio[j]),
            ci=np.quantile(ratios[:, 0] - ratios[:, j], [0.025, 0.975]).tolist(),
        )
        for j, k in enumerate(ARMS)
        if j
    }
    return dict(
        pieces=len(mat),
        returned_pages=int((mat[:, 1] > 0).sum()),
        sites=int(total[0]),
        proposed=int(total[1]),
        matched=int(total[2]),
        soft_f1=dict(zip(ARMS, ratio.tolist())),
        gain=delta,
        accepted=bool(ratio[0] >= 0.25 and all(r["ci"][0] > 0 for r in delta.values())),
        mean_on_all=float(total[4] / total[0]),
        mean_given_match=float(total[4] / total[2]),
        supplied_given_match=float(total[-1] / total[2]),
    )


def study(part, info, records, meta, archive, truth, reference, locator):
    tr = rows(info, part, "reference")
    pieces = panel(archive["source"], part)
    refs = take(truth, pieces, "facsimile") == 0
    ix = {r.index: i for i, r in enumerate(pieces)}
    assert len(ix) == len(pieces)
    path = ROOT.parent / (part + "-image.npz")
    assert sha(path) == archive["panels"][part]["arrays"]
    with np.load(path, allow_pickle=False) as f:
        supplied = dice(f["brush"], refs)
    photo, store = files(part)
    assert sha(store) == meta["arrays"] and sha(photo) == meta["original_and_predictions"]
    with np.load(store, allow_pickle=False) as f:
        mask = f["brush"]
        counts = f["counts"]
        assert np.array_equal(donors(counts), f["donor"]) and stamp(mask) == meta["mask"]
        methods = [mask, f["base"], mask[f["donor"]]]
    data = []
    ledger = []
    idx = 0
    seen = set()
    with ZipFile(photo) as z:
        for j, (t, p, n, prior) in enumerate(zip(tr, records, counts, locator, strict=True)):
            labels = [ix[r["address"]] for r in t["sites"]]
            assert all(pieces[u].piece == t["piece"] and u not in seen for u in labels)
            seen.update(labels)
            both = hits(t, p["camera"])
            assert prior["piece"] == t["piece"] and prior["arms"]["camera"] == both
            assert n == len(p["camera"]["rects"])
            assert len(t["sites"]) == len(labels)
            if n:
                # The writer emits at most 1024 cells per image. Read every stored prediction from its pixels.
                items = Folio.join(
                    z.read(k) for k in z.namelist() if k.startswith("prediction/" + str(j) + "/")
                )
                actual = np.stack([c.pixels()[:, :, 0] == 0 for c in items.cells])
                if not np.array_equal(actual, mask[idx : idx + n]):
                    raise ValueError("Frame disagreement")
            score = np.zeros(4)
            linked = []
            if both["edges"]:
                a, b, _ = zip(*both["edges"], strict=True)
                ia = np.asarray(labels)[list(a)]
                ib = idx + np.asarray(b)
                allscores = [dice(m[ib], refs[ia]) for m in methods] + [supplied[ia]]
                score = np.stack(allscores).sum(1)
                linked = [list(r) for r in zip(a, b, *(m.tolist() for m in allscores), strict=True)]
            data.append([len(labels), int(n), len(linked), int(p["admitted"]), *score.tolist()])
            ledger.append(dict(part=part, ordinal=j, whole=data[-1], linked=linked))
            idx += n
    if len(seen) != len(refs) or idx != len(mask):
        raise ValueError("incomplete sources")
    mat = np.array(data)
    scores = {key: comparison(mat, flag) for key, flag in (("all", False), ("admitted", True))}
    assert np.allclose(scores["all"]["sites"], reference["pairs"])
    return scores, ledger


def run(pin, location, drawing):
    cg = cpu()
    start = time.perf_counter()
    release = verify(FREEZE, pin)
    if (
        RESULT.exists()
        or release["plan"] != PLAN
        or sha(OUT / "plan.md") != PLAN
        or bindings() != release["implementation"]
    ):
        raise ValueError("unmatched evidence")
    camera = verify(REPORT, location)
    old = verify(OUT.parent.parent / "result.json", drawing)
    archive = verify(CROP, old["freeze"])
    assert release["tracer"] == archive["fit"] and release["camera"] == camera["freeze"]
    info, records = released(camera["freeze"])
    truth = arrays(("facsimile",))["facsimile"]
    loc = list(load_rows(LEDGER, camera["ledger"]))
    final = {}
    ledger = []
    for k in PANELS:
        scores, items = study(
            k,
            info,
            records[k],
            release["results"][k],
            archive,
            truth,
            old["panels"][k],
            [e for e in loc if e["part"] == k],
        )
        ledger.extend(items)
        final[k] = scores
        print(k, scores, flush=True)
    ok = bool(old["paired_pass"] and all(x["all"]["accepted"] for x in final.values()))
    auto = bool(
        camera["accepted"]
        and old["paired_pass"]
        and all(x["admitted"]["accepted"] for x in final.values())
    )
    write(
        RESULT,
        dict(
            results=final,
            requested=ok,
            automatic=auto,
            location=location,
            drawing=drawing,
            freeze=pin,
            code=sha(Path(__file__)),
            ledger=save_rows(SCORES, ledger),
            seed=SEED,
            draws=10000,
            resources=receipt(cg, start),
        ),
    )
    print(sha(RESULT), ok, auto)


if __name__ == "__main__":
    run(*sys.argv[1:])
