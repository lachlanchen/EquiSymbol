"""Does the model read the beside-form printing? Fit two small classifiers on CPU."""

from collections import Counter, defaultdict
import math
import time

import cv2
import numpy as np
from safetensors.torch import save
import torch
from torch.nn import functional as F

from radial.stream_caption import W, H, ReaderNet, CaptionReader, thumbnail, neighbor_box, grayscale
from radial.stream_plate import PageReader
from radial.stream_routing import PageGate, BookReader
from research.stream_caption_pages import labeled, acquire, OUT, LOCAL, MANIFEST, STUDY, sha, read, write
from research.train_stream_column import expense
from research.train_stream_plates import FIT as SENSOR, CONF, match
from research.train_stream_routing import WEIGHT, FIT as ROUTING
from research.emit_stream_routing import bindings as version

PIN = "d2e260f92f390709b5afd444b5a5d7ca99734d66919bbcf80982b30b735878d6"
PIN_ROUTE = "877ecd64e43ae1185c4dea48f6dbc34c7fa724d92761c49d5e280b0ffc0cd038"
FIT = OUT / "fit.json"
MODES = ("caption", "form")
STEPS = 1792
SEED = 4985023
BATCH = 32


def bindings():
    if not PIN or sha(MANIFEST) != PIN:
        raise ValueError("Wrong pages")
    files = (
        STUDY,
        MANIFEST,
        "research/stream_caption_pages.py",
        "research/train_stream_caption.py",
        "radial/stream_caption.py",
        "tests/test_stream_caption.py",
    )
    return {**version(PIN_ROUTE), **{str(p): sha(p) for p in files}}


def plates():
    return BookReader(
        PageGate.load(WEIGHT, read(ROUTING)["model"]),
        PageReader.load(CONF / "reader.json", read(SENSOR)["card"]),
    )


def arrays():
    rng = np.random.default_rng(SEED)
    items = list(labeled("fit", PIN))
    names = Counter(s for _, pairs in items for box, s in pairs if "□" not in s)
    table = defaultdict(Counter)
    labels = [None, *sorted(names)]
    data = {name: [] for name in MODES}
    y = []

    def add(img, rect, other, s):
        data["caption"].append(thumbnail(img, other))
        data["form"].append(thumbnail(img, rect))
        y.append(labels.index(s))

    for r, pairs in items:
        gray = grayscale(acquire(r))
        w, h = gray.size
        for j, (box, s) in enumerate(pairs):
            if s not in names:
                s = None
            table[f"{len(pairs)},{j}"][s] += 1
            add(gray, box, neighbor_box(w, h, box), s)
        for i in range(2):
            x, y0 = map(int, rng.uniform([0, 0], [0.48 * w, 0.82 * h]))
            rect = (x, y0, x + int(0.091 * w), y0 + int(0.146 * w))
            add(gray, rect, rect, None)
        add(gray, None, None, None)
    rank = {k: max(c, key=lambda z: (c[z], z or "")) for k, c in table.items()}
    return labels, {k: np.stack(v) for k, v in data.items()}, np.array(y), rank


def development(labels):
    if not labels:
        return None
    book = plates()
    data = {key: [] for key in MODES}
    y = []
    from radial.stream_caption import cluster

    for r, refs in labeled("dev", PIN):
        pic = acquire(r)
        result = book.read(pic)
        assoc = {
            j: labels.index(refs[i][1]) if refs[i][1] in labels else -1
            for i, j, _ in match([z[0] for z in refs], [z.box for z in result.items])
        }
        assert result.vote.turns == 0
        g = grayscale(pic)
        for j in cluster(result.items):
            rect = result.items[j].box
            data["form"].append(thumbnail(g, rect))
            data["caption"].append(thumbnail(g, neighbor_box(*pic.size, rect)))
            y.append(assoc.get(j, -1))
    return {k: torch.from_numpy(np.stack(v)).unsqueeze(1) for k, v in data.items()}, np.array(y)


def augment(part, rng):
    n = len(part)
    theta = rng.uniform(-0.055, 0.055, n)
    dx = rng.uniform(-2.4, 2.4, n)
    dy = rng.uniform(-2.9, 2.9, n)
    scale = rng.uniform(0.89, 1.13, (n, 2))
    x = np.empty_like(part)
    for i, p in enumerate(part):
        tr = np.asarray([[scale[i, 0], theta[i]], [-theta[i], scale[i, 1]]])
        xy = [dx[i] + W * 0.5, dy[i] + H * 0.5] - tr @ [W * 0.5, H * 0.5]
        im = cv2.warpAffine(
            p, np.column_stack([tr, xy]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        if rng.random() < 0.21:
            im = cv2.GaussianBlur(im, (3, 3), rng.uniform(0.30, 0.78))
        x[i] = im
    strength = rng.uniform(0.65, 1.43, (n, 1, 1)).astype("f4")
    x = (x * strength + rng.normal(0, 0.017, size=x.shape).astype("f4")).clip(0, 1)
    return torch.from_numpy(x).unsqueeze(1)


def train(mode, labels, data, y, test, truth):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    weights = np.bincount(y)[y] ** (-0.50)
    weights /= weights.sum()
    net = ReaderNet(len(labels))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.012)
    decay = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, epochs=1, steps_per_epoch=STEPS, pct_start=0.08, final_div_factor=200.0
    )
    best = None
    history = []
    target = torch.from_numpy(y)
    begin = time.perf_counter()
    for j in range(1, STEPS + 1):
        sample = rng.choice(len(data), size=BATCH, p=weights)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(augment(data[sample], rng)), target[sample])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if j % 256:
            continue
        net.eval()
        with torch.inference_mode():
            logits = net(test)
            p = logits.softmax(-1).numpy()
            ok = truth >= 1
            nll = float(F.cross_entropy(logits[ok], torch.from_numpy(truth[ok])))
            assert math.isfinite(nll)
        row = dict(
            step=j,
            dev_nll=nll,
            correct=int((p.argmax(1) == truth).sum()),
            visible=len(truth),
            cost=float(loss.detach()),
        )
        history.append(row)
        print(mode, row, round(time.perf_counter() - begin, 2))
        key = (nll, j)
        if best is None or key < best[0]:
            best = (key, save(net.state_dict()), p.copy())
        net.train()
    (_, step), raw, p = best
    trials = []
    for threshold in [0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99, 0.995] if mode == "caption" else [0.0]:
        active = (p.max(1) >= threshold) & (p.argmax(1) > 0)
        hit = active & (p.argmax(1) == truth)
        trials.append(dict(threshold=threshold, assigned=int(active.sum()), hits=int(hit.sum())))
    choice = max(
        trials,
        key=lambda t: (2 * t["hits"] / (t["assigned"] + max(1, (truth >= 1).sum())), t["threshold"]),
    )
    outfile = LOCAL / (mode + ".safetensors")
    outfile.write_bytes(raw)
    card = dict(
        mode=mode,
        step=step,
        threshold=choice["threshold"],
        history=history,
        trials=trials,
        labels=labels,
        model=sha(outfile),
        bytes=len(raw),
        parameters=sum(p.numel() for p in net.parameters()),
        elapsed=time.perf_counter() - begin,
    )
    re = CaptionReader.load(outfile, card)
    with torch.inference_mode():
        assert np.array_equal(p, re.net(test).softmax(-1).numpy())
    return card


def verify(pin):
    if not pin or sha(FIT) != pin:
        raise ValueError("Unsealed weights")
    card = read(FIT)
    if card["bindings"] != bindings():
        raise ValueError("Earlier model changed")
    for m in MODES:
        if card[m]["model"] != sha(LOCAL / (m + ".safetensors")):
            raise ValueError("Weight change")
    return card


def fit():
    if FIT.exists():
        raise FileExistsError(FIT)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    t, c = time.perf_counter(), time.process_time()
    meta = bindings()
    labels, x, y, rank = arrays()
    dev, target = development(labels)
    print("start", len(y), len(target))
    result = {k: train(k, labels, x[k], y, dev[k], target) for k in MODES}
    write(
        FIT,
        dict(
            bindings=meta,
            seed=SEED,
            batch=BATCH,
            steps=STEPS,
            examples=len(y),
            histogram=np.bincount(y).tolist(),
            rank=rank,
            **result,
            cost=expense(t, c),
        ),
    )
    verify(sha(FIT))
    print("closed", sha(FIT))


if __name__ == "__main__":
    fit()
