"""Check every picture, then compare hidden and visible sites on paired paragraphs."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from math import log
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
import torch
from radial.stream_picture_check import Dictionary, pack, unpack
from radial.stream_scalar import RADIX
from research import train_stream_impressions as fit, emit_stream_impressions as production
from research import reserve_stream_impressions as reserve
from research.replay_stream_page_ink import cjk
from research.stream_legend import sha, write
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

HERE = "research/grade_stream_impressions.py"
RESULT = reserve.PUB / "result.json"
CASES = reserve.PUB / "comparisons.jsonl.gz"
SAMPLES = reserve.PUB / "examples"
EVIDENCE = reserve.HOME / "grades.npz"
SIZE = fit.SIZE
CODE = 223
SEED = 8122827
DRAWS = 10000
ARMS = production.ARMS
SLOTS = production.SLOTS
WIDTH = production.SHAPES
ROOT = production.INPUT
INTERVALS = reserve.prior.STEPS


def target(panel):
    keys = np.asarray([[ord(text[i]) for i in row["holes"]] for row, text in panel], dtype=np.int64)
    assert keys.shape == (len(panel), SLOTS)
    # Reconstruct the teacher image from the source lookup, including every
    # out-of-bank occurrence. No model calls or substitution of a nearest name.
    dev = torch.device("cpu")
    eye = fit.core.Images.load(dev)
    values = eye.lookup[torch.from_numpy(keys)].long()
    assert int(values.min()) >= 0
    pixels = (255 * eye.views(values, "print", None)[..., 128:]).round().byte().numpy()
    bank, index = fit.alphabet(eye)
    tiles = bank.tiles.numpy()
    assert np.array_equal(tiles, production.fetch_bank(dev).tiles.numpy())
    rank = {v.tobytes(): i for i, v in enumerate(tiles)}
    y = np.array([rank.get(x.tobytes(), -1) for x in pixels.reshape(-1, 256)]).reshape(keys.shape)
    reference_code = index.numpy()[keys]
    hist = np.bincount(index[index != fit.SKIP].numpy(), minlength=SIZE)
    seen = reference_code != fit.SKIP
    assert np.array_equal(y[seen], reference_code[seen])
    assert int(hist.sum()) == 48568 and hist.min() > 0
    return dict(
        codes=keys, pixels=pixels, seen=seen, bank=tiles, rank=y, aliases=np.where(y < 0, 0, hist[y])
    )


def codes(digits):
    m = digits.astype(np.int64)
    assert ((0 <= m) & (m < np.array(RADIX))).all()
    x = (m[..., 0] * 96 + m[..., 1]) * 64 + m[..., 2]
    return x + (x >= 0xD800) * 2048


def blocks(flags):
    return np.logical_and.reduceat(flags, np.cumsum((0,) + INTERVALS[:-1]), axis=-1)


def open_outputs(panel, bank):
    ids = np.array([r["index"] for r, t in panel])
    with np.load(ROOT / production.NPZ, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    assert np.array_equal(ids, data["ids"])
    images = {}
    with ZipFile(ROOT / production.ART) as z:
        expected = {f"{k}/{idx}.png" for k in ARMS for idx in ids}
        assert set(z.namelist()) == expected and len(z.namelist()) == len(expected)
        for k in ARMS:
            out = np.stack([unpack(z.read(f"{k}/{idx}.png")).numpy() for idx in ids])
            assert out.shape == (len(panel), 2, SLOTS, 256)
            if k != "raw":
                idx = data[k + "_address"]
                assert idx.shape == out.shape[:-1] and idx.min() >= 0 and idx.max() < len(bank)
                assert np.array_equal(out, bank[idx])
            images[k] = out
    assert data["raw_symbols"].shape == images["raw"].shape[:-1] + (3,)
    return images, data


def coordinates(n, base):
    ids = np.arange(n, dtype=np.int64)
    a, b = divmod(ids, base)
    return np.stack([a, b, (a + b) % base, (a + 2 * b) % base], axis=1)


def add_scores(logits, coords, widths):
    # Independent single-precision summation order. Use elementwise gathers,
    # with one legal output for each distinct bitmap.
    x = logits[:, coords[:, 0]]
    for k, offset in enumerate(np.cumsum(widths)[:-1], 1):
        x += logits[:, coords[:, k] + offset]
    return x


def verify_laws(data, pictures, bank, answer):
    answers = np.broadcast_to(answer[:, None, :], data["dense_address"].shape).reshape(-1)
    size = len(answers)
    old = Dictionary(torch.from_numpy(bank)).nearest(
        torch.from_numpy(pictures["raw"].reshape(-1, 256)), 128
    )
    for v, key in [(old.index, "address"), (old.ties, "tie"), (old.distance, "d2")]:
        assert np.array_equal(v.numpy(), data["nearest_" + key].ravel())
    coords = np.fromfile(ROOT / "prototypes.i16", dtype="<i2").astype(np.int64).reshape(SIZE, 3)
    assert ((coords >= 0) & (coords < np.array(RADIX))).all()
    small = coordinates(SIZE, CODE)
    audits = {}
    bits = {}
    for name in production.SCORES:
        discrepancy = 0.0
        sufficient = 0
        bounds = []
        with (ROOT / (name + ".bin")).open("rb") as f:
            for begin in range(0, size, 128):
                last = min(begin + 128, size)
                n = last - begin
                raw = np.fromfile(f, dtype="<f4", count=n * WIDTH[name]).reshape(n, WIDTH[name])
                if name == "dense":
                    z = raw
                else:
                    z = add_scores(
                        raw,
                        small if name == "compact" else coords,
                        [CODE] * 4 if name == "compact" else RADIX,
                    )
                cols = z.argmax(1)
                peak = z[np.arange(n), cols]
                assert np.isfinite(z).all()
                assert np.array_equal(cols, data[name + "_address"].ravel()[begin:last])
                assert np.array_equal(
                    (z == peak[:, None]).sum(1), data[name + "_tie"].ravel()[begin:last]
                )
                centered = z.astype(np.float64) - peak[:, None]
                logp = -np.log(np.exp(centered).sum(1))
                delta = np.abs(logp - data[name + "_logp"].ravel()[begin:last])
                discrepancy = max(discrepancy, float(delta.max()))
                ix = answers[begin:last]
                need = -(centered[np.arange(n), ix] + logp) / log(2)
                bounds.append(np.where(ix >= 0, need, np.inf))
                if name == "compact":
                    # An individual certificate is sufficient only at a strict margin.
                    a = raw.reshape(n, 4, CODE).astype(np.float64)
                    j = small[cols]
                    selected = np.take_along_axis(a, j[..., None], axis=2).copy()[:, :, 0]
                    np.put_along_axis(a, j[..., None], -np.inf, axis=2)
                    margin = selected - a.max(2)
                    gap = margin.sum(1) - np.maximum(0, margin.max(1))
                    np.testing.assert_allclose(
                        gap, data["compact_margin"].ravel()[begin:last], rtol=0, atol=1e-10
                    )
                    sufficient += int((gap > 0).sum())
            assert not f.read(1)
        assert discrepancy < 1e-4
        bits[name] = np.concatenate(bounds).reshape(data[name + "_address"].shape)
        audits[name] = dict(
            rows=size,
            max_logp_error=discrepancy,
            positive_margin=sufficient if name == "compact" else None,
        )
        print("laws", name, audits[name], flush=True)
    return bits, audits


def masses(values):
    valid = np.isfinite(values)
    return dict(
        finite=int(valid.sum()),
        zero=int((~valid).sum()),
        bits_per_supported=float(values[valid].mean()) if valid.any() else None,
    )


def counts(fields, mask):
    n = int(mask.sum())
    result = {}
    for k, values in fields.items():
        if k == "bits":
            result[k] = masses(values[mask])
        elif k == "square":
            result[k] = float(values[mask].mean()) if n else None
        else:
            result[k] = int(values[mask].sum())
    return dict(n=n, **result)


def variables(ref, pictures, data, bits):
    output = {}
    for k, img in pictures.items():
        whole = (img == ref["pixels"][:, None]).all(-1)
        label = codes(data[k + "_symbols"]) == ref["codes"][:, None]
        delta = (img.astype(np.float32) - ref["pixels"][:, None]) / 255.0
        square = np.square(delta).mean(-1)
        fields = dict(image=whole, name=label, both=whole & label, square=square)
        if k in bits:
            fields.update(bits=bits[k])
        output[k] = fields
    return output


def weights(groups, n, draws=DRAWS):
    rng = np.random.default_rng(SEED)
    b = np.zeros((draws, n), np.uint16)
    for k in reserve.pages.GROUPS:
        indices = np.flatnonzero(groups == k)
        if len(indices):
            ids = rng.choice(indices, (draws, len(indices)))
            np.add.at(b, (np.arange(draws)[:, None], ids), 1)
    assert (b.sum(1) == n).all()
    return b.astype(np.float64)


def contrast(b, m, a, d):
    assert m.shape == a.shape == d.shape and m.dtype == a.dtype == d.dtype == bool
    gain = m & a & ~d
    loss = m & ~a & d
    n = int(m.sum())
    v = gain.sum(1).astype(np.float64) - loss.sum(1)
    valid = b @ m.sum(1).astype(np.float64)
    with np.errstate(invalid="ignore"):
        draws = (b @ v) / valid
    finite = np.isfinite(draws)
    return dict(
        n=n,
        gains=int(gain.sum()),
        losses=int(loss.sum()),
        difference=float(v.sum() / n) if n else None,
        undefined=int((~finite).sum()),
        ci95=np.percentile(draws[finite], [2.5, 97.5]).tolist() if finite.any() else None,
    )


def summarize(panel, ref, measures, b):
    langs = cjk(ref["codes"])
    splits = {
        "all": np.ones_like(langs),
        "cjk": langs,
        "other": ~langs,
        "unsupported": ref["rank"] < 0,
        "collision": ref["aliases"] > 1,
    }
    output = {}
    for v, view in enumerate(production.VIEWS):
        condition = {}
        for group, m in splits.items():
            condition[group] = {
                k: counts({label: t[:, v, :] for label, t in fields.items()}, m)
                for k, fields in measures.items()
            }
        for group, m in [("image", np.ones_like(langs)), ("name", np.ones_like(langs))]:
            values = {k: blocks(f[group][:, v, :]) for k, f in measures.items()}
            condition[group + "_gaps"] = {
                k: dict(hits=int(s.sum()), n=s.size) for k, s in values.items()
            }
        output[view] = condition
    paired = {}
    for arm, control in (
        ("compact", "dense"),
        ("dense", "nearest"),
        ("compact", "nearest"),
        ("frozen", "nearest"),
        ("compact", "frozen"),
        ("dense", "frozen"),
        ("compact", "raw"),
        ("dense", "raw"),
        ("frozen", "raw"),
    ):
        point = {}
        for var in ("image", "name"):
            for key in ("all", "cjk"):
                point[var + "_" + key] = contrast(
                    b, splits[key], measures[arm][var][:, 0], measures[control][var][:, 0]
                )
            a, d = blocks(measures[arm][var][:, 0]), blocks(measures[control][var][:, 0])
            point[var + "_gaps"] = contrast(b, np.ones_like(a), a, d)
        paired[arm + "-" + control] = point
    return output, paired


def decision(coverage, pairs):
    def passes(pair, field, margin=0):
        report = pairs[pair][field]
        return report["undefined"] == 0 and report["ci95"][0] > margin

    eligible = (
        coverage["paragraphs"] >= 256
        and coverage["ideographs"] >= 1024
        and coverage["paragraphs_with_ideographs"] >= 64
    )
    short = (
        eligible
        and passes("compact-dense", "image_all", -0.01)
        and passes("compact-dense", "image_cjk", -0.02)
    )
    usable = {
        k: eligible
        and passes(k + "-nearest", "image_all")
        and passes(k + "-nearest", "image_cjk")
        and passes(k + "-raw", "name_all", -0.02)
        for k in production.SCORES
    }
    choice = "compact" if short and usable["compact"] else "dense" if usable["dense"] else None
    return dict(eligible=eligible, competitive=short, useful=usable, learned=choice)


def first_examples(panel, mask, pictures, stats):
    earlier = stats["nearest"]["image"][:, 0]
    samples = {}
    for arm in production.SCORES:
        then = stats[arm]["image"][:, 0]
        for direction, ok in [("gain", then & ~earlier), ("loss", ~then & earlier)]:
            locations = np.argwhere(ok & mask)
            key = arm + "_" + direction
            if not len(locations):
                samples[key] = None
                continue
            i, j = map(int, locations[0])
            pages = {}
            for name, image in pictures.items():
                stamp = image[i, 0, j]
                blob = pack(torch.from_numpy(stamp).view(1, 1, 256))
                assert np.array_equal(unpack(blob).numpy()[0, 0], stamp)
                digest = sha256(blob).hexdigest()
                path = SAMPLES / (digest + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(blob)
                assert sha(path) == digest
                pages[name] = dict(
                    png=digest,
                    image=bool(stats[name]["image"][i, 0, j]),
                    name=bool(stats[name]["name"][i, 0, j]),
                )
            samples[key] = dict(experiment_index=panel[i][0]["index"], hole=j, arms=pages)
    return samples


def main(pin):
    start = perf_counter()
    root = cpu()
    if RESULT.exists() or CASES.exists() or EVIDENCE.exists():
        raise FileExistsError("Retain previous results")
    signed = production.authenticate(pin)
    panel = list(reserve.open_panel(fit.SOURCE))
    assert signed["output"]["rows"] == len(panel)
    ref = target(panel)
    pictures, data = open_outputs(panel, ref["bank"])
    bits, audits = verify_laws(data, pictures, ref["bank"], ref["rank"])
    evidence = variables(ref, pictures, data, bits)
    names = np.array([r["collection"] for r, t in panel])
    b = weights(names, len(panel))
    reporting, paired = summarize(panel, ref, evidence, b)
    kind = cjk(ref["codes"])
    examples = first_examples(panel, kind, pictures, evidence)
    records = []
    for i, (r, text) in enumerate(panel):
        records.append(
            dict(
                index=r["index"],
                source=r["collection"],
                cjk=int(kind[i].sum()),
                supported=int((ref["rank"][i] >= 0).sum()),
                ambiguous=int((ref["aliases"][i] > 1).sum()),
                scores={
                    k: {
                        v: {key: int(q[i, j].sum()) for key, q in fields.items() if q.dtype == bool}
                        for j, v in enumerate(production.VIEWS)
                    }
                    for k, fields in evidence.items()
                },
            )
        )
    count = dict(
        paragraphs=len(panel),
        sites=kind.size,
        ideographs=int(kind.sum()),
        paragraphs_with_ideographs=int(kind.any(1).sum()),
        sources=Counter(names.tolist()),
        code_unseen=int((~ref["seen"]).sum()),
        unsupported=int((ref["rank"] < 0).sum()),
        collision=int((ref["aliases"] > 1).sum()),
    )
    criteria = decision(count, paired)
    groups = {}
    for k in reserve.pages.GROUPS:
        where = names == k
        if not where.any():
            continue
        groups[k] = {
            a: counts(
                {field: t[where, 0] for field, t in fields.items()},
                np.ones((int(where.sum()), SLOTS), bool),
            )
            for a, fields in evidence.items()
        }
    np.savez(
        EVIDENCE,
        rank=ref["rank"],
        cjk=kind,
        ids=data["ids"],
        **{k + "_" + field: t for k, v in evidence.items() for field, t in v.items()},
    )
    per = save_rows(CASES, records)
    assert sha(production.FREEZE) == pin
    cost = receipt(root, start)
    assert cost["seconds"] < 1800 and cost["swap_bytes"] == 0
    write(
        RESULT,
        dict(
            freeze=pin,
            code=sha(HERE),
            signals=sha(EVIDENCE),
            paragraphs=per,
            bootstrap=dict(seed=SEED, draws=DRAWS, strata="collection"),
            coverage=count,
            measured=reporting,
            paired=paired,
            criteria=criteria,
            cases=examples,
            audit=audits,
            groups=groups,
            cost=cost,
        ),
    )
    print("decision", criteria, sha(RESULT), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
