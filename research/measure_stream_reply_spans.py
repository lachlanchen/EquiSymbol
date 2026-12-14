"""Count response programs, verify both readings of the source and measure added optical keys."""

from pathlib import Path
from types import SimpleNamespace
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import save_file, load_file

from research import stream_reply_spans as r
from research import stream_visual_dialogue as d
from research import stream_episodes as original
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt
from research import prepare_stream_pages as pages
from radial.stream_folio import Folio
from radial.stream_intermediate import data_matrix
from radial.stream_page_fill import optical


def render(dest, keys):
    start = perf_counter()
    fit, dev = [
        np.load(d.HERE / (part + "-counts.npy"), allow_pickle=False)[:, : d.END].sum(0)
        for part in ("fit", "dev")
    ]
    used = (fit + dev) > 0
    used[keys] = False
    extra = np.flatnonzero(used)
    assert len(extra) == 378 and (fit[extra] > 0).all()
    codec, joint = pages.lexicon()
    eye = pages.camera()
    spelling = joint.alphabet.spelling
    book = load_file(d.TYPED)["canonical"]
    batches = []
    # A sample of old prints, including both sides of the ten-face boundary.
    check = np.unique(np.r_[np.arange(0, len(keys), 192), 34839, 34840, len(keys) - 1])
    for group in (keys[check], extra):
        q = Folio(tuple(spelling.cell(chr(int(z))) for z in group))
        for key, g in zip(group, q.cells, strict=True):
            assert spelling.read(g.rgba) == chr(int(key)).encode()
        actual = Folio.join([*q.strip_labels().pages(columns=16)])
        assert actual == q.strip_labels()
        obs = optical(eye, actual, frozenset()).half()
        (repeat,) = pages.OpticalReader.observe(SimpleNamespace(camera=eye), [actual])
        assert torch.equal(obs, data_matrix(repeat, len(group)).half())
        batches.append(obs)
    drift = (batches[0].float() - book[check].float()).abs()
    witness = dict(
        subset=len(check),
        nonzero=int(drift.count_nonzero()),
        max=float(drift.max()),
        pixels=float(drift[:, 128:].max()),
        rows=int((drift > 0).any(1).sum()),
    )
    print("different grouping", witness, flush=True)
    assert witness["pixels"] == 0 and witness["max"] < 0.001
    # Reconstruct the original cache at original batch boundaries, including
    # the short final group. Small CPU kernels may round differently when the
    # identical images are submitted in a differently sized batch.
    for i in range(0, len(keys), 512):
        group = keys[i : i + 512]
        page = Folio(tuple(spelling.cell(chr(int(z))) for z in group))
        (measure,) = pages.OpticalReader.observe(SimpleNamespace(camera=eye), [page.strip_labels()])
        recovered = data_matrix(measure, len(group)).half()
        if not torch.equal(recovered, book[i : i + len(group)]):
            raise ArithmeticError(
                ("Original cache mismatch", i, float((recovered - book[i : i + len(group)]).abs().max()))
            )
    print("original batches", len(keys), flush=True)
    save_file(
        dict(canonical=batches[1], keys=torch.tensor(extra, dtype=torch.int32)),
        str(dest / "extra.safetensors"),
    )
    return dict(
        new=len(extra),
        old=len(keys),
        regrouping=witness,
        milliseconds=1000 * (perf_counter() - start),
        fit=int(fit[extra].sum()),
        dev=int(dev[extra].sum()),
        distinct=int(batches[1].unique(dim=0).size(0)),
    )


def aggregate(items, tab, ii=None):
    if ii is not None:
        items, tab = items[ii], tab[ii]
    one = tab[:, 0] == 2
    stats = tab.sum(axis=0).tolist()
    stats[6] = int(tab[:, 6].max(initial=0))
    return dict(
        pairs=len(items),
        inputs=int(items["s"].sum()),
        targets=int(items["t"].sum()),
        max_steps=int(tab[:, 0].max(initial=0)),
        single=int(one.sum()),
        whole_lift=int((one & (tab[:, 2] == 1)).sum()),
        **dict(zip(r.FIELDS, stats, strict=True)),
    )


def run(part, reader, storage, dest):
    start = perf_counter()
    items = np.load(d.HERE / (part + ".npy"), mmap_mode="r", allow_pickle=False)
    tasks = original.rows(part, storage)
    n = len(items)
    units = np.empty((n, 8), dtype="<u2")
    for k in range(0, n, 65536):
        group = items[k : k + 65536]
        raw = reader.pack(group)
        assert np.array_equal(group["t"], raw[:, 1] + raw[:, 3] + raw[:, 7]) and np.max(raw) < 65536
        assert np.array_equal(raw[:, 0], raw[:, 1] + raw[:, 2] + raw[:, 7])
        assert np.array_equal(raw[:, 7], 1 + 2 * (group["kind"] & 1))
        units[k : k + len(group)] = raw
        if k % 1048576 == 0:
            print(part, k, n, round(perf_counter() - start, 3), flush=True)
    np.save(dest / (part + ".npy"), units[:, 0], allow_pickle=False)
    rng = np.random.default_rng(8122902)
    active = tasks["file"][items["row"]]
    per = []
    counts = dict()
    checked = 0
    for group in original.SETS:
        which = [i for i, h in enumerate(storage["sources"]) if h["task"].startswith(group + "/")]
        ii = np.flatnonzero(np.isin(active, which))
        if not len(ii):
            raise ValueError(group)
        detail = aggregate(items, units, ii)
        indices = set(map(int, rng.choice(ii, min(50, len(ii)), replace=False)))
        indices.update(int(ii[units[ii, j].argmax()]) for j in range(8))
        for k in sorted(indices):
            selected = items[k : k + 1]
            x, y = reader.archive.gather(reader.tokens, selected, int(items["s"][k]), int(items["t"][k]))
            expect = reader.independent(x[0].tolist(), y[0].tolist())
            length = len(expect)
            u, v = reader.pack(selected, x.shape[1] + 4, length + 1)
            assert length == units[k, 0]
            assert np.array_equal(x, u[:, :-4]) and np.all(u[:, -4:] == d.PAD)
            assert v[0, :length].tolist() == expect and v[0, -1, 0] == r.IGNORE
            checked += 1
        per.append(dict(collection=group, probes=len(indices), **detail))
    for s, t in (
        (384, 96),
        (768, 192),
        (1024, 256),
        (1536, 512),
        (2048, 768),
        (3072, 1024),
        (4096, 1536),
        (4096, 2048),
    ):
        ii = (items["s"] <= s) & (units[:, 0] <= t)
        counts[f"{s}x{t}"] = dict(
            pairs=int(ii.sum()),
            inputs=int(items["s"][ii].sum()),
            targets=int(items["t"][ii].sum()),
            actions=int(units[:, 0][ii].sum()),
        )
    return dict(
        all=aggregate(items, units),
        coverage=counts,
        collections=per,
        independent=checked,
        seconds=perf_counter() - start,
    )


def trial(reader):
    items = np.load(d.HERE / "fit.npy", mmap_mode="r", allow_pickle=False)
    rng = np.random.default_rng(8122903)
    # Random physical seeks with the original unpadded answer providing a safe ceiling.
    tab = []
    for s, t in ((128, 32), (256, 128), (512, 128), (768, 256), (1536, 512), (4096, 2048)):
        indices = np.flatnonzero((items["s"] <= s) & (items["t"] <= t) & (items["s"] > s // 2))
        n = min(384, 24576 // (s + t))
        times = []
        assert len(indices) > n
        for _ in range(33):
            r = items[rng.choice(indices, n, replace=False)]
            start = perf_counter()
            x, y = reader.pack(r, s, t)
            times.append(1000 * (perf_counter() - start))
            assert x.shape == (n, s) and y.shape == (n, t, 4)
        tab.append(
            dict(
                shape=[n, s, t],
                count=len(times) - 1,
                median=float(np.median(times[1:])),
                p95=float(np.quantile(times[1:], 0.95)),
            )
        )
    return tab


def main(rule):
    started = perf_counter()
    cg = cpu()
    if r.CARD.exists() or r.HERE.exists() or not __debug__ or rule != r.RULE or sha(r.PROTOCOL) != rule:
        raise ValueError("Require signed method and new destination")
    index = d.checked(r.INDEX)
    storage = d.strict()
    pins = {
        str(p): sha(p)
        for p in (
            d.ROWS,
            r.PROTOCOL,
            r.SOURCE,
            "research/stream_reply_spans.py",
            "research/measure_stream_reply_spans.py",
            "radial/stream_page_fill.py",
            "radial/stream_folio.py",
            "radial/stream_unlabelled_reader.py",
            "radial/stream_intermediate.py",
            "radial/stream_optical_words.py",
            pages.HERE,
            pages.CAMERA,
            pages.CARD,
        )
    }
    keys, frequent = r.alphabet()
    with TemporaryDirectory(dir=d.HERE, prefix="lift-") as tmp:
        dest = Path(tmp) / "programs"
        dest.mkdir()
        optical = render(dest, keys)
        print(optical, flush=True)
        assert index["fit"]["storage"] == index["dev"]["storage"]
        tokens = np.empty(index["fit"]["storage"], dtype="<u2")
        start = 0
        for s in storage["sources"]:
            p = original.symbols(s)
            tokens[start : start + len(p)] = p
            start += len(p)
        assert start == len(tokens)
        reader = r.ProgramReader(tokens, frequent)
        fit = run("fit", reader, storage, dest)
        dev = run("dev", reader, storage, dest)
        jobs = trial(reader)
        assert all(sha(p) == h for p, h in pins.items())
        files = {p.name: sha(p) for p in sorted(dest.iterdir())}
        data = dict(
            method=rule,
            index=r.INDEX,
            code=pins,
            files=files,
            binary=reader.binary,
            observations=optical,
            fit=fit,
            dev=dev,
            random_access_ms=jobs,
            cost=receipt(cg, started),
        )
        dest.rename(r.HERE)
    write(r.CARD, data)
    print("actions", sha(r.CARD), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
