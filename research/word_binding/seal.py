"""Before grading, verify photographs, evidence updates, crops and singleton packets."""

import sys
from zipfile import ZipFile
from collections import Counter
import numpy as np

from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import binding_eyes as v, reading, ink
from . import source, emit, study as s
from .study import c, pages


def opened(pin):
    r, b = s.read("emit", pin)
    if set(r["files"]) != set(emit.FILES) or r["counts"]["questions"] != 1584:
        raise ValueError("Incomplete emission")
    for k, h in r["files"].items():
        c.check(s.W / k, h)
    return r, b


def records(r):
    return c.consume(s.W / emit.OUTPUT, r["files"][emit.OUTPUT])


def values(fd, meta, *shape):
    if meta["offset"] != fd.tell() or meta["bytes"] != np.prod(shape) * 4:
        raise ValueError("Inconsistent score address")
    raw = fd.read(meta["bytes"])
    if c.digest(raw) != meta["sha"]:
        raise ValueError("Corrupt score")
    x = np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite score")
    return x


def recalc(factors, real, detail):
    """Use positive weights and an explicit deletion at the leading site."""
    b, a, e = factors
    la = np.column_stack((a, np.zeros(4)))
    logw = la[:, None, :] + np.concatenate((e, np.zeros((*e.shape[:2], 1))), axis=-1)
    weight = np.exp(logw - logw.max(axis=-1, keepdims=True))
    den = weight.sum(-1)
    post = weight / den[..., None]
    logpart = np.log(den) + logw.max(axis=2)
    logg = la.max(axis=1) + np.log(np.exp(la - la.max(axis=1, keepdims=True)).sum(1))
    score = b + (logpart - logg[:, None]).sum(0)
    j = int(real.argmax())
    n = len(b)
    delta = float(abs(score - real).max())
    assert delta < 0.0002 and int(score.argmax()) == detail["double_choice"]
    np.testing.assert_allclose(post[:, j], detail["roles"], atol=2.0e-11, rtol=1.0e-10)
    # Remove every site through the survival identity independently.
    survival = np.prod(1.0 - post[:, :, :-1], axis=0)
    gross = np.exp(score - score.max())
    erased = gross[:, None] * survival
    certain = np.max(np.delete(gross, j)) if n > 1 else 0.0
    ratio = certain / gross[j] + 1.0e-9
    assert int((survival[j] > ratio).sum()) == detail["certified"]
    assert int(((1.0 - post[:, j, :-1].sum(0)) > ratio).sum()) == detail["simple"]
    idx = int(detail["most_influential"])
    changed = set(detail["changed"])
    assert 0 <= idx < n and changed <= set(range(n))
    hat = erased.argmax(0)
    if n > 1:
        top = np.partition(erased, -2, axis=0)[-2:]
        close = top[1] - top[0] <= 1.0e-10
    else:
        close = np.zeros(n, bool)
    assert all(close[k] or (k in changed) == (int(hat[k]) != j) for k in range(n))
    assert not any(survival[j, k] > ratio for k in changed)
    # Explicitly delete the site from the competing sums as well.
    sub = np.delete(weight, idx, axis=2)
    after = b + (np.log(sub.sum(-1)) + logw.max(axis=2) - logg[:, None]).sum(0)
    np.testing.assert_allclose(
        np.exp(after - score.max()), erased[:, idx], atol=1.0e-10, rtol=1.0e-10
    )
    assert abs(float(after[j] - score[j]) - detail["log_survival"]) < 1.0e-9
    assert close[idx] or int(after.argmax()) == int(detail["alternative"])
    return delta, Counter(
        interventions=n,
        ambiguous=int(close.sum()),
        double_changed=int(int(score.argmax()) != j),
        explicit=1,
    )


def audit(photo, src, rows, item, fd, z, seen):
    for k in ("ordinal", "id", "rgb", "size"):
        assert item[k] == src[k]
    assert src["donor"] == pages.donor(rows, src["ordinal"])
    for key, i in (("intact", src["ordinal"]), ("exchanged", src["donor"])):
        q = rows[i]
        picture = source.picture(q)
        _, boxes, n = v.windows(picture)
        assert item["queries"][key] == dict(
            id=q["id"], picture=ink.visual_hash(picture), boxes=boxes, count=n
        )
    assert set(item["views"]) == set(s.VIEWS)
    boxes = np.asarray(item["boxes"])
    n = len(boxes)
    assert 1 <= n <= v.g.COUNT and boxes.shape == (n, 4)
    assert (boxes[:, :2] >= 0).all() and (boxes[:, 2:] <= photo.size).all()
    assert (boxes[:, 2:] > boxes[:, :2]).all()
    conf = np.asarray(item["confidence"])
    assert (
        len(conf) == n
        and np.all((conf >= 0) & (conf <= 1))
        and (np.diff(conf) <= 0).all()
    )
    area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    big = int(area[:10].argmax())
    paths = np.asarray(item["paths"])
    assert paths.shape == (n, 16) and ((paths >= 0) & (paths <= 37)).all()
    total = Counter(questions=1, proposals=n)
    drift = 0.0
    for view in s.VIEWS:
        rec = item["views"][view]
        detail = rec["detail"]
        fields = detail["factors"]
        b = values(fd, fields[0], n)
        a = values(fd, fields[1], 4, n)
        e = values(fd, fields[2], 4, n, n)
        assert len(fields) == 3 and set(rec["scores"]) == set(s.CONDITIONS) | {"metric"}
        scores = {k: values(fd, f, n) for k, f in sorted(rec["scores"].items())}
        d, tally = recalc((b, a, e), scores["binding"], detail)
        drift = max(d, drift)
        total.update(tally)
        assert set(rec["arms"]) == set(s.MODES)
        for mode, f in rec["arms"].items():
            j = (
                0
                if mode == "peak"
                else big
                if mode == "large"
                else int(scores[mode].argmax())
            )
            assert f["index"] == j and f["box"] == boxes[j].tolist()
            assert paths[j].tolist() == f["spell"]
            assert (f["reading"], f["stop"]) == v.reading(f["spell"])
            crop = Glyph.from_image(photo.crop(f["box"]))
            key = f["packet"]
            if key not in seen:
                payload = z.read(key + ".eqg")
                assert c.digest(payload) == key
                pkt = reading.opaque(payload)
                assert len(pkt.cells) == 1 and np.array_equal(
                    pkt.cells[0].pixels(), crop.pixels()
                )
                seen[key] = pkt.cells[0].digest
            assert seen[key] == f["glyph"] == crop.digest
            if mode in ("blind", "peak", "large"):
                assert f == item["views"]["intact"]["arms"][mode]
            total.update(decisions=1)
    return total, drift


def main(pin):
    t = s.begin("seal")
    r, b = opened(pin)
    b = b | s.bind(s.R / "seal.py")
    total = Counter()
    worst = 0.0
    rows = s.inputs()
    seen = {}
    with ZipFile(pages.IMAGES) as photos, ZipFile(s.W / emit.PIXELS) as z, (
        s.W / emit.VALUES
    ).open("rb") as fd:
        for src, item in zip(rows, records(r), strict=True):
            counts, drift = audit(
                pages.member(photos, src), src, rows, item, fd, z, seen
            )
            total.update(counts)
            worst = max(worst, drift)
            if total["questions"] % 200 == 0:
                print(dict(total), worst, flush=True)
        assert sorted(z.namelist()) == sorted(key + ".eqg" for key in seen)
        assert not fd.read(1)
    total["packets"] = len(seen)
    assert all(total[k] == val for k, val in r["counts"].items())
    assert total["decisions"] == 1584 * 3 * 8 and total["explicit"] == 1584 * 3
    s.publish(
        "seal", t, b, emit=pin, counts=dict(total), max_log_drift=worst, passed=True
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
