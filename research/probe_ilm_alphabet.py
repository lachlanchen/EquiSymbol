"""Read real, unencoded impressions with a user-replaceable visual vocabulary."""

from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
from math import sqrt
from pathlib import Path
from time import perf_counter
from PIL import ImageOps
import sys
import torch

from radial.ilm.language import Glyph, Folio, Input
from radial.ilm.alphabet import Alphabet, Gate
from radial.ilm.impressions import mask, picture
from radial.ilm.mark_encoder import load_encoder
from research import prepare_ilm_impressions as data, verify_ilm_impressions as replay
from research.stream_legend import sha, read, write

OUT = data.PUB / "alphabet"
PLAN = OUT / "protocol.md"
RESULT = OUT / "result.json"
PRIVATE = data.HOME / "alphabet"
ROWS = PRIVATE / "rows.json"
CAL = PRIVATE / "thresholds.json"
CORE = (
    "radial/ilm/alphabet.py",
    "radial/ilm/impressions.py",
    "radial/ilm/mark_encoder.py",
    "radial/ilm/language.py",
    "radial/ilm/quotation.py",
    "radial/stream_folio.py",
    "radial/stream_scroll_input.py",
    "research/verify_ilm_impressions.py",
    "research/recount_ilm_impressions.py",
    "research/probe_ilm_alphabet.py",
    "research/verify_ilm_alphabet.py",
)


def order(c):
    return sha256(f"hand-gallery/{c}".encode("ascii")).digest()


def absent(c):
    return not (sha256(f"ilm-absent-1/{c}".encode("ascii")).digest()[-1] & 3)


def reference():
    ink, folds, counts = data.alphabet()
    order0 = sorted(ink, key=order)
    assert len(order0) == 20975
    font = data.Face("reference")
    glyphs = {}
    for c in order0:
        g = Glyph.from_image(ImageOps.invert(font.render(c)))
        assert mask(g) == ink[c] and g.text is None
        glyphs[c] = g
    return order0, glyphs, folds


def tape(cells):
    return Input().stream(*(Folio(tuple(cells[i : i + 2048])) for i in range(0, len(cells), 2048)))


def restore(grade, recount, served, plan):
    assert sha(PLAN) == plan and sha(replay.OUT) == served
    assert sha(replay.counted.OUT) == recount == read(replay.OUT)["recount"]
    assert read(replay.OUT)["grade"] == grade == read(replay.counted.OUT)["grade"]
    g, f, _, ids, truth = replay.counted.review(grade)
    chosen = g["decision"]["candidate"] if g["decision"]["opt_in"] else "604223-detached"
    w = f["binding"]["fits"][chosen]["weights"]
    file = replay.training.MODELS / (chosen + ".safetensors")
    assert sha(file) == w
    start = perf_counter()
    model = load_encoder(file, w)
    elapsed = perf_counter() - start
    return (
        model,
        ids,
        truth,
        dict(
            grade=grade,
            recount=recount,
            served=served,
            plan=plan,
            choice=chosen,
            weights=w,
            qualified=g["decision"]["opt_in"],
            software={p: sha(Path(p)) for p in CORE},
        ),
        elapsed,
    )


def interval(x, n):
    if n == 0:
        return dict(count=x, n=n, rate=None, wilson95=None)
    z = 1.959963984540054
    p = x / n
    off = z * sqrt(x * (1 - p) + z * z / 4)
    return dict(
        count=x,
        n=n,
        rate=p,
        wilson95=[
            max(0.0, (x + z * z / 2 - off) / (n + z * z)),
            min(1.0, (x + z * z / 2 + off) / (n + z * z)),
        ],
    )


def outcomes(rows):
    full = sum(r["full"]["position"] == r["gold"] for r in rows)
    byte = sum(r["byte"]["position"] == r["gold"] for r in rows)
    same = sum(r["full"]["position"] == r["byte"]["position"] for r in rows)
    gain = sum(r["byte"]["position"] == r["gold"] != r["full"]["position"] for r in rows)
    loss = gain + full - byte
    total = len(rows)
    summary = dict(
        n=total,
        float=interval(full, total),
        byte=interval(byte, total),
        agree=interval(same, total),
        disagreements=total - same,
        changed_wrong=total - same - gain - loss,
        improved=gain,
        worsened=loss,
        agreement_pass=same * 100 >= 99 * total and (full - byte) * 100 <= total,
    )
    masks = {}
    present = [r for r in rows if r["included"] is not None]
    omitted = [r for r in rows if r["included"] is None]
    for name in ("forced", "score", "gap", "both"):
        admit = [r for r in present if r["accept"][name]]
        correct = sum(r["partial"]["position"] == r["included"] for r in admit)
        wrong = sum(r["accept"][name] for r in omitted)
        targets = len(present)
        masks[name] = dict(
            present=targets,
            missing=len(omitted),
            covered=interval(len(admit), targets),
            precision=interval(correct, len(admit)),
            correct=interval(correct, targets),
            false_accept=interval(wrong, len(omitted)),
        )
    summary["reduced"] = masks
    summary["gate_pass"] = (
        masks["both"]["correct"]["rate"] >= 0.5 and masks["both"]["false_accept"]["rate"] <= 0.05
    )
    return summary


def recover(r, gate):
    response = r.visual(gate)
    assert len(response) == len(r.query) and len(response.projection.holes) == len(response)
    digest = sha256()
    for i, h in enumerate(r.hits):
        assert h and h.other is not None and h.gap >= 0
        a = r.original(i)
        b = r.candidate(i)
        c = r.return_at(i, gate)
        original = r.query.cells[i]
        partner = r.references[0].cells[h.position]
        assert (a.visual.cells, b.visual.cells) == ((original,), (partner,))
        assert a.origin[0]["position"] == i and b.origin[0]["position"] == h.position
        assert (
            a.copy.apply(r.query).visual == a.visual and b.copy.apply(r.references[0]).visual == b.visual
        )
        expected = b if gate.accepts(h) else a
        assert c == expected and c.visual.cells == (response.cells[i],)
        digest.update(a.copy.packet + b.copy.packet + c.copy.packet + response.cells[i].rgba)
    return dict(
        positions=len(r.hits),
        source=r.query.fingerprint,
        visual=response.fingerprint,
        reference=r.references[0].fingerprint,
        coordinate_and_pixel_sha256=digest.hexdigest(),
    )


def probe(models, x, style, scalar, all_ids, part_ids, pins):
    times = {}
    trials = {}
    for name, m in models.items():
        start = perf_counter()
        r = m.align(x)
        times[name] = perf_counter() - start
        trials[name] = r
    if style == "long":
        assert not CAL.exists()
        missing = [h for h, c in zip(trials["partial"].hits, scalar, strict=True) if c not in part_ids]
        assert len(missing) > 19
        write(
            CAL,
            dict(
                source=x.fingerprint,
                bindings=pins,
                n=len(missing),
                cutoff=asdict(Gate.calibrate(missing)),
            ),
        )
    record = read(CAL)
    assert record["bindings"] == pins
    gate = Gate(**record["cutoff"])
    rows = []
    for i, c in enumerate(scalar):
        other = part_ids.get(c)
        assert (other is None) == absent(c)
        h = trials["partial"].hits[i]
        assert h
        rows.append(
            dict(
                gold=all_ids[c],
                included=other,
                accept=dict(
                    forced=True,
                    score=h.score > gate.score,
                    gap=h.gap > gate.margin,
                    both=gate.accepts(h),
                ),
                **{k: asdict(t.hits[i]) for k, t in trials.items()},
            )
        )
    report = outcomes(rows)
    # Verify both copy packets against the actual page and reference, for every method.
    report["delivery"] = {
        k: recover(r, gate if k == "partial" else Gate(-2, 0)) for k, r in trials.items()
    }
    report["query_seconds"] = times
    return rows, report


def main(*pins):
    start = perf_counter()
    root = data.cpu()
    if RESULT.exists() or ROWS.exists() or CAL.exists():
        raise FileExistsError("Original results present")
    model, ids, truth, materials, load = restore(*pins)
    warm = tape([picture(bytes([0, 255] * 512)), picture(bytes([255, 0] * 512))])
    for compact in (False, True):
        Alphabet(model, warm, compact=compact).align(warm)
    initial = perf_counter()
    all_codes, images, folds = reference()
    for split in ids:
        assert sorted(ids[split]) == sorted(folds[split])
    reduced_codes = [c for c in all_codes if not absent(c)]
    all_positions = {c: i for i, c in enumerate(all_codes)}
    part_positions = {c: i for i, c in enumerate(reduced_codes)}
    full = tape([images[c] for c in all_codes])
    part = tape([images[c] for c in reduced_codes])
    render = perf_counter() - initial
    indexes = {}
    timing = {}
    for name, b, flag in [("full", full, False), ("byte", full, True), ("partial", part, True)]:
        t = perf_counter()
        m = Alphabet(model, b, compact=flag)
        elapsed = perf_counter() - t
        assert m.slots == tuple(range(len(b)))
        indexes[name] = m
        timing[name] = dict(
            positions=len(b),
            reference=b.fingerprint,
            seconds=elapsed,
            vector_bytes=m.vector_bytes,
            mask_bytes=m._visible.numel(),
            input_bytes=sum(len(g.rgba) for g in b.cells),
        )
        print(name, timing[name], flush=True)
    assert torch.equal(
        indexes["byte"]._codes, torch.round(indexes["full"]._codes.clamp(-1.0, 1.0) * 127).to(torch.int8)
    )
    timing["partial"]["codes_changed_after_deletion"] = int(
        (
            indexes["partial"]._codes
            != indexes["byte"]._codes[:, [all_positions[c] for c in reduced_codes]]
        )
        .any(-1)
        .sum()
    )
    rows = {}
    scores = {}
    for face in data.PANELS:
        column = ids["calibration" if face == "long" else "transfer"]
        scalars = [column[i] for i in truth[face]]
        obs = replay.original(face, scalars)
        rows[face], scores[face] = probe(
            indexes, obs, face, scalars, all_positions, part_positions, materials
        )
        print(face, scores[face]["disagreements"], scores[face]["reduced"]["both"], flush=True)
    write(ROWS, rows)
    q = materials["qualified"]
    policy = dict(
        use_bytes=q and all(scores[n]["agreement_pass"] for n in data.TEST),
        recommend_both=q and all(scores[n]["gate_pass"] for n in data.TEST),
    )
    usage = data.receipt(root, start)
    assert usage["seconds"] < 2700 and not usage["swap_bytes"]
    write(
        RESULT,
        dict(
            bindings=materials,
            thresholds=sha(CAL),
            n=read(CAL)["n"],
            cutoff=read(CAL)["cutoff"],
            private=sha(ROWS),
            panels=scores,
            indexes=timing,
            decision=policy,
            seconds=dict(restore=load, originals=render),
            cost=usage,
        ),
    )
    print(policy, sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
