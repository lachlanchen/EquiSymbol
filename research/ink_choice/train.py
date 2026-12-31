"""Recreate every original thumbnail. Fit without any answers or held pages."""

from hashlib import sha256
from collections import Counter
import sys
from time import perf_counter
import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from research.one_field import pictures as material, layout as initial
from research.stream_runtime import job
from research.train_stream_glance import signature
from research.train_stream_corpus import energy
from research.reading_switch import study as old
from equisymbol import ink_choice as ink
from . import study as s
from .study import c


def recover():
    old_pixels = material.checked(s.LAYOUT)
    receipt = c.read(material.OUT, s.LAYOUT)
    original = receipt["bindings"]
    roster = list(material.load_rows(material.INDEX, receipt["rows"]))
    assert len(roster) == 4096
    images = np.empty((len(roster), 2, 96, 96), dtype="u1")
    portrait = np.empty((material.N, 2, 96, 96), dtype="u1")
    # Only the passages named by the print roster, without their questions.
    corpus = material.corpus
    sources = corpus.verified(original["print"])
    wanted = {x["source"] for x in roster[: material.N]}
    passages = {
        i: x["passage"]
        for i, x in enumerate(
            material.load_rows(corpus.ROWS, sources["private"][corpus.ROWS.name])
        )
        if i in wanted
    }
    assert len(passages) == material.N
    streams = (
        material.printed(original["print"]),
        material.documents(original["document"]),
    )
    addresses = sha256()
    for k, stream in enumerate(streams):
        for j, (metadata, raw) in enumerate(stream):
            i = k * material.N + j
            row = roster[i]
            assert {a: row[a] for a in metadata} == metadata and c.digest(raw) == row[
                "image"
            ]
            assert np.array_equal(old_pixels[i], material.thumbnail(raw))
            images[i] = ink.planes(raw)
            if k == 0:
                text = passages[row["source"]]
                assert row["group"] == c.digest(text.encode())
                page = ink.pages.observe(text)
                portrait[i] = ink.planes(page.picture())
                addresses.update(bytes.fromhex(ink.pages.tag(page.marks.payload)))
            if (i + 1) % 256 == 0:
                print("pages", i + 1, flush=True)
        assert j == material.N - 1
    kinds = [z["kind"] for z in roster]
    assert Counter(kinds) == {"en": 1024, "zh": 1024, "scan": 2048}
    return (
        dict(labels=old_pixels[:, None, :, :], photo=images, direct=portrait),
        kinds,
        addresses.hexdigest(),
    )


def fit(name, pix, kinds, owner):
    t = perf_counter()
    seed = initial.SEED
    device = owner.device
    torch.manual_seed(seed)
    draw = np.random.Generator(np.random.PCG64(seed))
    noise = torch.Generator(device=device).manual_seed(seed)
    maker = initial.Layout if name == "labels" else ink.Inspector
    net = maker().to(device)
    init = signature(net)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01, fused=True)
    x = torch.from_numpy(pix).to(device).float() / 255
    y = torch.tensor(
        [k != "en" for k in kinds[: len(pix)]], device=device, dtype=x.dtype
    )
    history = []
    before = energy(owner.gpus)
    for i in range(20):
        record = initial.epoch(net, opt, x, y, draw, noise)
        history.append(record)
        if (i + 1) % 5 == 0:
            print(name, i + 1, record["mean"], flush=True)
    net.eval()
    with torch.no_grad():
        prediction = torch.cat([net(a) for a in x.split(64)])
        assert torch.isfinite(prediction).all() and signature(net) != init
        good = (prediction > 0) == y.bool()
        path = s.WORK / (name + ".safetensors")
        assert not path.exists()
        save_file(net.cpu().state_dict(), path)
        bound = c.sha(path)
        replay = ink.restore(name, bound, device)
        assert signature(replay) == signature(net)
        assert torch.equal(prediction, torch.cat([replay(a) for a in x.split(64)]))
        after = energy(owner.gpus)
        return dict(
            initial=init,
            epochs=history,
            updates=sum(v["batches"] for v in history),
            inputs=c.digest(pix.tobytes()),
            count=len(y),
            training_correct=int(good.sum()),
            training_counts=Counter(kinds[: len(y)]),
            weights=bound,
            bytes=path.stat().st_size,
            parameters=sum(p.numel() for p in net.parameters()),
            energy=[before, after],
            seconds=perf_counter() - t,
        )


def main(rule):
    assert rule == s.RULE
    t, b = s.begin(
        "fit",
        s.ROOT / "train.py",
        s.NET,
        s.FIXED,
        "equisymbol/visual_dialogue/print_run.py",
        "equisymbol/one_field.py",
        "equisymbol/scan_pixels.py",
        initial.SOURCE,
        *material.CODE,
        c.check(material.OUT, s.LAYOUT),
        c.check(initial.OUT, old.CHOICE),
        c.check(old.file("source"), s.SOURCE),
        c.check(old.file("check"), s.PAST),
    )
    assert not any(
        (s.WORK / (k + ".safetensors")).exists() for k in ("labels", "photo", "direct")
    )
    cv2.setNumThreads(1)
    data, kinds, proofs = recover()
    prev = c.read(initial.OUT, old.CHOICE)
    with job(0.67) as owner:
        assert owner.world == 1 and "4090" in torch.cuda.get_device_name()
        results = {n: fit(n, x, kinds, owner) for n, x in data.items()}
        base = results["labels"]
        assert base["initial"] == prev["initial"]
        for n in ("labels", "photo"):
            r = results[n]
            assert r["updates"] == 1280 and [v["sha"] for v in r["epochs"]] == [
                v["sha"] for v in prev["epochs"]
            ]
        assert results["direct"]["updates"] == 640
        peak = torch.cuda.max_memory_allocated()
    assert c.cost(t)["wall_s"] < 45 * 60
    s.end(
        "fit",
        t,
        b,
        proofs=proofs,
        training=results,
        sha={k: z["weights"] for k, z in results.items()},
        device=torch.cuda.get_device_name(),
        peak=peak,
        torch=str(torch.__version__),
        cv2=cv2.__version__,
        seed=initial.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
