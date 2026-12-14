"""Replay actual hidden images, ablate optical information and certify a pixel observer."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import numpy as np
from safetensors.torch import load_file
import torch

from radial.stream_picture_check import Dictionary, pack, unpack, reduced
from radial.stream_scalar import modes
from radial.stream_visual_encoder import Configuration, Painter, GLYPH
from research import train_stream_pages as train, stream_page_schedule as order
from research import stream_visual_pretraining as core, prepare_stream_pages as source
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_foreign_features import resources

BIND = "8a9b8377a0b8261a0f619c859e00fa86ba610892b3bd4e5a23e1ef8c4c57ba10"
PLAN = source.PUBLIC / "ink-replay.md"
PLAN_SHA = "309137f52350d041257e0eb269d7983722bbdd734cf34b43d2f55dd936189dcb"
THEORY = source.PUBLIC.parent / "theory/page.json"
RECEIPT = source.PUBLIC / "ink-replay.json"
STORE = source.PRIVATE / "ink-replay"
HERE = "research/replay_stream_page_ink.py"
PROTOCOL_SEED = 8122711
MASK = core.HIDDEN
VIEWS = (
    "network",
    "restored",
    "swapped",
    "sixteen",
    "binary",
    "white",
    "clean",
    "erased",
    "backwards",
    "nearest",
)
DEPENDS = [
    HERE,
    "radial/stream_picture_check.py",
    "research/formal/StreamPage.lean",
    "tests/test_stream_picture_check.py",
    "tests/test_replay_stream_page_ink.py",
    str(THEORY),
]
POOLED = (
    "exact_mean",
    "bits_mean",
    "square_mean",
    "visible_exact_mean",
    "visible_bits_mean",
    "visible_square_mean",
    "ground_accuracy",
    "ground_bits_mean",
)


def recovered(pin, owner):
    if not __debug__ or not pin or sha(train.FINAL) != pin or sha(train.SCHEDULE) != BIND:
        raise ValueError("Original terminal receipt and schedule required")
    if (
        sha(PLAN) != PLAN_SHA
        or sha(THEORY) != "be8220d9dfaaf0ae8ef2d338b802106832f1ef317eea99c47165d3a4217a3f70"
    ):
        raise ValueError("Intervention or proof changed")
    fit = read(train.FINAL)
    meta = read(train.SCHEDULE)
    assert fit["curve"] == sha(train.CURVE) and fit["schedule"] == BIND
    info = source.authenticated(meta["source"])
    curve = read(train.CURVE)
    assert train.pins() == meta["code"] and meta["source"] == fit["source"]
    assert sha(meta["basis"][0]) == meta["basis"][1]
    n = meta["steps"]
    assert curve["schedule"] == BIND and curve["step"] == fit["steps"] == n
    assert [v["step"] for v in curve["assessments"]] == meta["checks"]
    assert [v["step"] for v in curve["checkpoints"]] == meta["saves"]
    assert curve["assessments"][0] == fit["initial"] and curve["assessments"][-1] == fit["final"]
    assert curve["checkpoints"][-1] == fit["selected"] and fit["selected"]["step"] == n
    assert [r["step"] for r in curve["batches"]] == list(range(train.REPORT, n + 1, train.REPORT))
    for row in curve["batches"]:
        assert row["lr"] == train.rate(row["step"], n) and row["seconds"] > 0
        assert np.isfinite([row["loss"], row["norm"], *row["train"].values()]).all()
    assert sum(r["seconds"] for r in curve["batches"]) == fit["elapsed_train"]
    for k, v in fit["counts"].items():
        assert v == sum(r["train"][k] for r in curve["batches"])
    assert curve["sessions"] == fit["runs"]
    verify = [0] + [r["step"] for r in curve["sessions"]]
    assert verify[-1] == n and all(
        r["start"] == start and start < r["step"]
        for r, start in zip(curve["sessions"], verify[:-1], strict=True)
    )
    net = Painter(Configuration(**fit["configuration"]))
    assert net.sizes() == fit["sizes"] == meta["parameters"]
    for record in curve["checkpoints"]:
        p = train.FOLDER / record["file"]
        assert sha(p) == record["weights"]
        net.load_state_dict(load_file(str(p)), strict=True)
        assert train.state_hash(net) == record["tensors"]
    recover = fit["recovery"]
    folder = train.directory(n)
    assert recover == read(folder / "index.json") == read(train.CURRENT)
    assert recover["schedule"] == BIND and recover["step"] == n
    p = folder / "recovery.pt"
    assert sha(p) == recover["checkpoint"]
    saved = torch.load(p, map_location="cpu", weights_only=True)
    net.load_state_dict(saved["model"], strict=True)
    assert train.state_hash(net) == fit["selected"]["tensors"]
    for k in ("step", "schedule", "assessments", "batches", "checkpoints"):
        assert saved["state"][k] == curve[k]
    state = saved["optimizer"]["state"]
    assert len(state) == len(list(net.parameters())) and set(int(s["step"]) for s in state.values()) == {
        n
    }
    for v in state.values():
        assert torch.isfinite(v["exp_avg"]).all() and torch.isfinite(v["exp_avg_sq"]).all()
    del saved, state
    indices, checked = order.validation(info)
    assert meta["dev"] == checked
    return fit, net.to(owner.device).eval(), indices


def palette(views):
    freq = np.fromfile(core.MATERIAL / "fit.counts", dtype="<u8")
    assert len(freq) == core.EDGE + 1
    raw = np.flatnonzero(freq[: core.EDGE])
    assert len(raw) == 48568
    keys = torch.tensor(raw, device=views.place)
    ids = views.lookup[keys].long()
    assert bool((ids >= 0).all())
    samples = views.views(ids[None], "print", None)[0, :, 128:]
    pictures = as_bytes(samples)
    collisions = Counter(v.tobytes() for v in pictures.cpu().numpy())
    counts = dict(
        rows=len(keys),
        unique=len(collisions),
        in_collision=sum(n for n in collisions.values() if n > 1),
        largest=max(collisions.values()),
        published_rows=0,
    )
    return keys, Dictionary(pictures), counts


def as_bytes(x):
    if not torch.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("Require normalized ink")
    return (x * 255).round().byte()


def ordinal(digits):
    x = (digits[..., 0] * 96 + digits[..., 1]) * 64 + digits[..., 2]
    return (x + (x >= 0xD800) * 2048).int()


def reverse_visible(inputs, roles):
    b, t, _ = inputs.shape
    keep = roles == GLYPH
    indices = torch.arange(t, device=inputs.device)[None].expand(b, t)
    order = torch.where(keep, indices, -1).sort(dim=1, descending=True).values
    rank = keep.long().cumsum(1) - 1
    reverse = order.gather(1, rank.clamp_min(0))
    pick = torch.where(keep, reverse, indices)
    return inputs.gather(1, pick[..., None].expand_as(inputs))


def gallery_bits(choices, raw, shape):
    return dict(
        nearest=raw[choices.index].int().view(shape),
        distance=choices.distance.int().view(shape),
        ties=choices.ties.int().view(shape),
    )


def batch(model, task, raw, observer, device, local):
    # The only path from the predicted images to readback is through a PNG file.
    shape = task.sites.shape
    with torch.autocast(device.type, dtype=torch.bfloat16):
        p, original = model(task.inputs, task.roles, task.sites)
        d, s = modes(original)
    ink = as_bytes(p)
    truth = as_bytes(task.ink)
    assert torch.equal(ink.float() / 255, p)
    visible = task.roles == GLYPH
    assert not task.inputs[~visible].any()
    actual = torch.from_numpy(raw.astype(np.int64)).to(device)
    target = actual.gather(1, task.sites)
    assert torch.equal(target < core.EDGE, task.valid) and torch.equal(
        ordinal(task.targets)[task.valid].long(), target[task.valid]
    )
    saved = local.with_suffix(".png")
    saved.write_bytes(pack(ink))
    images = unpack(saved.read_bytes()).to(device)
    assert torch.equal(ink, images)
    answers = dict(
        network=ordinal(d),
        valid=task.valid,
        target=target.int(),
        supported=task.supported,
        position=task.sites.short(),
        logp=s,
    )
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for label, image in [
            ("restored", images),
            ("swapped", images.flip(1)),
            ("sixteen", reduced(images)),
            ("binary", (images >= 128).byte() * 255),
            ("white", torch.zeros_like(images)),
            ("clean", truth),
        ]:
            digits, score = model.names.interpret(image.unflatten(-1, (16, 16)))
            if label == "swapped":
                digits, score = digits.flip(1), score.flip(1)
            answers[label] = ordinal(digits)
            answers[label + "_logp"] = score
        for label, x in [
            ("erased", torch.zeros_like(task.inputs)),
            ("backwards", reverse_visible(task.inputs, task.roles)),
        ]:
            _, changed = model(x, task.roles, task.sites)
            digits, score = modes(changed)
            answers[label], answers[label + "_logp"] = ordinal(digits), score
    codes, library = observer
    choice = library.nearest(images.flatten(0, 1))
    answers.update(gallery_bits(choice, codes, shape))
    answers["ink_mse"] = (p - task.ink).square().mean(-1)
    for v in answers.values():
        assert v.shape == shape and torch.isfinite(v).all()
    return {k: v.cpu().numpy() for k, v in answers.items()}


def certify_local(records, paths, observer, device, base):
    selected = []
    addresses = []
    page = 0
    for path in paths:
        restored = unpack(path.read_bytes())
        for row in restored:
            valid = records["valid"][page]
            for part, start, end in (("hidden", 0, MASK), ("visible", MASK, len(valid))):
                at = np.flatnonzero(valid[start:end])
                if len(at):
                    index = start + int(at[0])
                    selected.append(row[index])
                    addresses.append((page, index))
            page += 1
    assert page == len(records["valid"])
    rows, sites = np.array(addresses).T
    keys, bank = observer
    view = torch.stack(selected).to(device)
    begin = perf_counter()
    test = bank.certify(view)
    assert np.array_equal(records["nearest"][rows, sites], keys[test.winner].cpu().numpy())
    witnesses = base / "corners.png"
    witnesses.write_bytes(pack(test.witness[:, None]))
    assert torch.equal(unpack(witnesses.read_bytes())[:, 0].to(device), test.witness)
    gap = test.least_gap.cpu().numpy()
    stable = test.stable.cpu().numpy()
    strict = test.strict.cpu().numpy()
    best = keys[test.winner].cpu().numpy()
    other = keys[test.rival].cpu().numpy()
    assert np.array_equal(stable, (gap > 0) | ((gap == 0) & (best < other)))
    np.savez(
        base / "corner.npz",
        page=rows,
        site=sites,
        winner=best,
        rival=other,
        gap=gap,
        stable=stable,
        strict=strict,
    )

    def summary(sample):
        correct = (best == records["target"][rows, sites]) & sample
        return dict(
            n=int(sample.sum()),
            strict=int(strict[sample].sum()),
            stable=int(stable[sample].sum()),
            correct=int(correct.sum()),
            stable_correct=int(stable[correct].sum()),
            minimum=int(gap[sample].min()),
            maximum=int(gap[sample].max()),
            ties=int((gap[sample] == 0).sum()),
        )

    return dict(
        hidden=summary(sites < MASK), visible=summary(sites >= MASK), seconds=perf_counter() - begin
    )


def cjk(ids):
    # Ideograph blocks, including extension blocks up to U+3347F and compatibility forms.
    return np.logical_or.reduce(
        [
            (ids >= low) & (ids <= h)
            for low, h in (
                (0x3400, 0x4DBF),
                (0x4E00, 0x9FFF),
                (0xF900, 0xFAFF),
                (0x20000, 0x2A6DF),
                (0x2A700, 0x2EE5F),
                (0x2F800, 0x2FA1F),
                (0x30000, 0x3347F),
            )
        ]
    )


def summary(data, mask):
    n = int(mask.sum())
    truth = data["target"][mask]
    actual = data["network"][mask]
    seen = data["nearest"][mask]
    both = (seen == truth) & (actual == truth)
    common = actual == seen
    hits = {k: int((data[k][mask] == truth).sum()) for k in VIEWS}
    agree = {k: int((data[k][mask] == actual).sum()) for k in VIEWS[1:]}
    return dict(
        n=n,
        correct=hits,
        same_as_network=agree,
        both=int(both.sum()),
        agree_wrong=int((common & ~both).sum()),
        tie=int((data["ties"][mask] > 1).sum()),
        exact_drawing=int((data["distance"][mask] == 0).sum()),
        mse=float(data["ink_mse"][mask].mean()) if n else None,
    )


def intervals(windows, records, source=PROTOCOL_SEED, draws=10000):
    # Matched resampling at the window level, with fixed collection counts.
    rng = np.random.Generator(np.random.PCG64(source))
    intact = records["network"]
    truth = records["target"]
    out = {}
    numerators = {}
    for name, s in (("hidden", slice(None, MASK)), ("visible", slice(MASK, None))):
        include = records["valid"][:, s]
        denominator = include.sum(1)
        hit = (intact[:, s] == truth[:, s]) & include
        for k in ("erased", "backwards"):
            other = (records[k][:, s] == truth[:, s]) & include
            difference = hit.sum(1) - other.sum(1)
            tag = name + "_minus_" + k
            out[tag] = dict(
                n=int(denominator.sum()),
                gains=int((hit & ~other).sum()),
                losses=int((other & ~hit).sum()),
                difference=float(difference.sum() / denominator.sum()),
            )
            numerators[tag] = (difference, denominator)
    groups = [np.flatnonzero(windows == k) for k in np.unique(windows)]
    deltas = {k: [] for k in out}
    for start in range(0, draws, 250):
        m = min(draws - start, 250)
        subset = np.concatenate([g[rng.integers(len(g), size=(m, len(g)))] for g in groups], axis=1)
        for k, (v, d) in numerators.items():
            deltas[k].append(v[subset].sum(1) / d[subset].sum(1))
    for k, t in deltas.items():
        out[k]["ci95"] = np.quantile(np.concatenate(t), [0.025, 0.975]).tolist()
    return out


def records_report(groups, results, gallery):
    valid = results["valid"]
    truth = results["target"]
    letters, inv = np.unique(truth.reshape(-1), return_inverse=True)
    spaces = np.array([bool(k < core.EDGE and chr(int(k)).isspace()) for k in letters])[inv].reshape(
        valid.shape
    )
    regions = dict(
        overall=valid,
        nonspace=valid & ~spaces,
        cjk=valid & cjk(truth),
        outside_face=valid & ~results["supported"],
        absent_fit=valid & ~np.isin(truth, gallery),
    )
    bins = dict(hidden=np.arange(valid.shape[1]) < MASK, visible=np.arange(valid.shape[1]) >= MASK)

    def aggregate(active):
        return {k: summary(results, active & s[None]) for k, s in bins.items()}

    return dict(
        pooled={k: aggregate(v) for k, v in regions.items()},
        groups={k: aggregate(valid & (groups[:, None] == i)) for i, k in enumerate(source.GROUPS)},
        contrast=intervals(groups, results),
        bootstrap=dict(draws=10000, seed=PROTOCOL_SEED),
        exact_readback={
            k: dict(
                cells=int(valid.size),
                changed=int((results[k] != results["network"]).sum()),
                max_score_difference=float(np.abs(results[k + "_logp"] - results["logp"]).max()),
            )
            for k in ("restored", "swapped")
        },
    )


def decision(fit, replay, observer):
    final = fit["final"]
    start = fit["initial"]
    assert final.keys() == replay.keys()
    changes = {}
    drift = {}
    for k in [*source.GROUPS, "overall"]:
        a = final["overall"] if k == "overall" else final["groups"][k]
        b = replay["overall"] if k == "overall" else replay["groups"][k]
        changes[k] = {
            v: b[v] - a[v]
            for v in ("exact", "masked", "visible", "visible_exact", "ground_exact", "total", "covered")
        }
        drift[k] = {v: b[v] - a[v] for v in POOLED}
    report = observer["pooled"]["overall"]
    intact = replay["overall"]
    observed = all(
        report[k]["correct"]["network"] == intact[metric] and report[k]["n"] == intact[total]
        for k, metric, total in [("hidden", "exact", "masked"), ("visible", "visible_exact", "visible")]
    )
    conditions = dict(
        hidden_name=final["overall"]["exact_mean"] > start["overall"]["exact_mean"],
        hidden_bits=final["overall"]["bits_mean"] < start["overall"]["bits_mean"],
        hidden_ink=final["overall"]["square_mean"] < start["overall"]["square_mean"],
        library_bits=final["groups"]["library"]["bits_mean"] < start["groups"]["library"]["bits_mean"],
        png_names=all(row["changed"] == 0 for row in observer["exact_readback"].values()),
        identical_counts=not any(v for group in changes.values() for v in group.values()),
        cross_board=max(abs(v) for group in drift.values() for v in group.values()) <= 1e-5,
        mode_vs_raw=observed,
    )
    return dict(
        conditions=conditions, eligible=all(conditions.values()), hit_change=changes, mean_change=drift
    )


@torch.inference_mode()
def run(owner, pin):
    if STORE.exists() or RECEIPT.exists() or owner.world != 1:
        raise ValueError("Only a new single board replay")
    assert torch.get_float32_matmul_precision() == "highest"
    entry = perf_counter()
    first = energy(owner.gpus)
    fit, model, indices = recovered(pin, owner)
    data = core.Pages(train.lexicon()[0], "dev")
    assert data.source.binary == read(source.SOURCE)["dev"]["binary"]
    views = core.Images.load(owner.device)
    windows = train.bench_keys(data, indices, owner)
    score = train.assess(model, owner, views, windows, fit["steps"])
    model.eval()
    raw, bank, coverage = palette(views)
    observer = (raw, bank)
    print("original groups restored", score["overall"], coverage, flush=True)
    with TemporaryDirectory(dir=source.PRIVATE) as tmp:
        root = Path(tmp)
        paths = []
        pieces = []
        for j, (i, values, seed) in enumerate(windows):
            task = core.fetch(views, values, seed)
            output = root / f"returned-{j:04}.png"
            records = batch(model, task, values, observer, owner.device, output)
            records["collection"] = np.full(len(values), i, np.int16)
            paths.append(output)
            pieces.append(records)
        combined = {k: np.concatenate([r[k] for r in pieces]) for k in pieces[0]}
        assert len(combined["valid"]) == 771
        measurements = records_report(combined["collection"], combined, raw.cpu().numpy())
        choices = decision(fit, score, measurements)
        print("decisions", choices["conditions"], flush=True)
        np.savez(root / "decisions.npz", **combined)
        proof = certify_local(combined, paths, observer, owner.device, root)
        hashes = {f.name: sha(f) for f in sorted(root.iterdir())}
        assert len(hashes) == len(pieces) + 3
        cost = resources(entry)
        assert cost["allocated"] <= 15 * 2**30 and cost["cgroup_peak"] <= 17 * 2**30 and not cost["swap"]
        result = dict(
            method=PLAN_SHA,
            fit=pin,
            weights=fit["selected"]["weights"],
            camera=fit["camera"],
            code={p: sha(p) for p in DEPENDS},
            schedule=BIND,
            source=fit["source"],
            private=hashes,
            panels=len(paths),
            windows=len(combined["valid"]),
            observer=coverage,
            certified=proof,
            assessment=score,
            conditions=choices,
            measurements=measurements,
            cost=cost,
            begin=first,
            end=energy(owner.gpus),
        )
        assert sha(train.FINAL) == pin and sha(PLAN) == PLAN_SHA
        root.rename(STORE)
        write(RECEIPT, result)
        print(sha(RECEIPT), proof, cost, flush=True)


if __name__ == "__main__":
    with job(0.61) as owner:
        run(owner, *sys.argv[1:])
