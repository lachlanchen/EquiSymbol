"""One calibration and one learned spacing readout on original training print."""

from collections import Counter
from hashlib import sha256
from functools import lru_cache
from math import ceil
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein
import torch
from safetensors.torch import save, load

from equisymbol.letter_parts import alphabet as a, camera, desk, release
from equisymbol.reading_spaces import gap
from research.letter_parts import study as original, reserve
from . import study as s
from .study import c

WEIGHT = "gaps.safetensors"
COUNT = (12288, 2048)
LANGUAGES = ("de", "es", "vi")
CODE = [
    s.R / "learn.py",
    original.R / "reserve.py",
    original.R / "study.py",
    "equisymbol/letter_parts/port.py",
    "tests/test_reading_spaces.py",
]


def previous(pin):
    if pin != release.CHECK:
        raise ValueError("Unexpected letter trial")
    check = original.read("check", pin)
    result = original.read("result", check["result"])
    prior = original.read("reopen", result["reopen"])
    pop = original.read("population", prior["population"])
    return prior, pop


def training(doc):
    pool = tuple({k: [] for k in LANGUAGES} for _ in COUNT)
    for q in original.rows(doc, reserve.COURSE):
        key = f"{s.SEED}-{q['lang']}-{q['i']}"
        kid = int(c.digest(key), 16) % 8 == 0
        pool[kid][q["lang"]].append(q)
    g = np.random.default_rng(s.SEED)
    for use, n in enumerate(COUNT):
        for i in range(n):
            lang = LANGUAGES[i % 3]
            group = pool[use][lang]
            q = group[int(g.integers(len(group)))]
            start = int(g.integers(max(1, len(q["text"]) - 84 + 1)))
            body = q["text"][start : start + 84].strip()
            if not body or set(a.HELD).intersection(body):
                raise ValueError("Held training letter")
            address = lang, q["i"], q["part"], start
            yield (
                use,
                address,
                body,
                int(g.integers(8)),
                int(g.integers(20, 41)),
                float(g.uniform(0.8, 1.2)),
            )


@lru_cache(maxsize=256)
def font(n, pt):
    return ImageFont.truetype(str(reserve.TRAIN[n]), pt)


def picture(body, face, size, scale):
    f = font(face, size)
    w = ceil(f.getlength(body)) + 2 * size
    image = Image.new("L", (w, 3 * size), 255)
    ImageDraw.Draw(image).text((size, 2 * size), body, font=f, fill=0, anchor="ls")
    return image.resize((round(w * scale), 3 * size), Image.Resampling.BILINEAR)


def labels(body, view):
    original = [(i, a.IDS[v]) for i, v in enumerate(body) if v != " "]
    right = [int(view.seq[k][0]) for k in view.positions]
    matches = {}
    for op in Levenshtein.opcodes([x[1] for x in original], right):
        if op.tag == "equal":
            for offset in range(op.dest_end - op.dest_start):
                matches[op.dest_start + offset] = op.src_start + offset
    for j, v in enumerate(view.sites):
        if j not in matches or matches.get(j + 1) != matches[j] + 1:
            yield "untied", None
            continue
        lo = original[matches[j]][0]
        hi = original[matches[j + 1]][0]
        flag = int(hi - lo > 1)
        yield ("usable" if v.permitted else "kept" if v.present else "blocked"), flag


@torch.inference_mode()
def build(net, pop):
    seen = [set(), set()]
    tally = [Counter(), Counter()]
    lines = [set(), set()]
    digest = sha256()
    found = [[], []]
    target = [[], []]
    letters = Counter()
    for i, (step, address, text, f, size, mul) in enumerate(training(pop)):
        stats = tally[step]
        lines[step].add(address[:2])
        seen[step].add(address)
        stats.update(lines=1, characters=len(text), reference_spaces=text.count(" "))
        letters.update(text)
        original_image = picture(text, f, size, mul)
        digest.update(original_image.tobytes())
        try:
            _, lines_seen = camera.resolve(original_image)
            if len(lines_seen) != 1:
                raise camera.Unreadable("Expected a single line")
            signals, width, body = lines_seen[0]
            logits = net(torch.from_numpy(signals[None]))[0]
            view = gap.analyze(body, width, logits)
        except camera.Unreadable:
            stats["failed"] += 1
            continue
        stats["nonspace"] += len(view.positions)
        for j, (condition, flag) in enumerate(labels(text, view)):
            stats[condition] += 1
            if flag:
                stats[condition + "_positive"] += 1
            if condition == "usable":
                found[step].append(view.features[j])
                target[step].append(flag)
        if i % 1024 == 0:
            print(i, len(found[step]), flush=True)
    assert not lines[0] & lines[1] and not set(letters) & set(a.HELD)
    groups = []
    for j, tc in enumerate(tally):
        tc.update(distinct=len(seen[j]), sentences=len(lines[j]))
        y = np.asarray(target[j], np.float32)
        assert tc["lines"] == COUNT[j] and len(y) > 4000 and len(np.unique(y)) == 2
        groups.append((np.stack(found[j]), y))
    return groups, tally, digest.hexdigest()


def threshold(scores, target):
    """Optimize total calibration errors with one cut and no split at a tie."""
    score = np.asarray(scores, np.float64)
    y = np.asarray(target, np.int64)
    if not (
        y.ndim == 1
        and score.shape == y.shape
        and len(y)
        and np.isfinite(score).all()
        and set(y.tolist()) <= {0, 1}
    ):
        raise ValueError("Invalid calibration inputs")
    order = np.argsort(-score, kind="stable")
    x = score[order]
    end = np.r_[x[1:] != x[:-1], True]
    levels = np.r_[np.nextafter(x[0], np.inf), x[end]]
    errors = np.r_[0, np.cumsum(1 - 2 * y[order])[end]] + y.sum()
    k = int(errors.argmin())
    cutoff = float(levels[k])
    assert int(((score >= cutoff) != y).sum()) == int(errors[k])
    return dict(
        limit=cutoff,
        errors=int(errors[k]),
        initial=int(y.sum()),
        pairs=len(y),
        ties=int(sum(errors == errors[k])),
    )


def fit(groups):
    x, y = map(torch.from_numpy, groups[0])
    model = gap.Spaces()
    model.center.copy_(x.mean(dim=0))
    model.unit.copy_(x.std(dim=0).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    loss = torch.nn.BCEWithLogitsLoss()
    history = []
    steps = 0
    for epoch in range(16):
        accum = 0.0
        for idx in torch.randperm(len(x)).split(1024):
            v = loss(model(x[idx]), y[idx])
            if not torch.isfinite(v):
                raise ArithmeticError("Nonfinite gap loss")
            accum += float(v.detach()) * len(idx)
            optimizer.zero_grad(set_to_none=True)
            v.backward()
            optimizer.step()
            steps += 1
        history.append(accum / len(x))
    model.eval().requires_grad_(False)
    x, y = groups[1]
    raw = save(model.state_dict())
    second = gap.Spaces().eval().requires_grad_(False)
    second.load_state_dict(load(raw))

    def measure(net):
        return torch.cat([net(v) for v in torch.from_numpy(x).split(1024)])

    score = measure(model)
    assert torch.equal(score, measure(second))
    return raw, dict(
        steps=steps,
        shape=gap.WIDTH,
        loss=history,
        params=sum(p.numel() for p in model.parameters()),
        bytes=len(raw),
        gaps=threshold(score.numpy(), y),
        peak=threshold(x[:, 0], y),
    )


def main(pin):
    timer, bindings = s.begin(
        "fit", *CODE, *reserve.TRAIN, c.check(original.path("check"), pin)
    )
    torch.set_num_threads(1)
    torch.manual_seed(s.SEED)
    refs, pop = previous(pin)
    camera_net = desk.sensor().sensor.net
    groups, tally, images = build(camera_net, pop)
    raw, doc = fit(groups)
    files = {WEIGHT: c.install(s.W / WEIGHT, lambda f: f.write(raw))}
    print(tally, doc, flush=True)
    s.finish(
        "fit",
        timer,
        bindings,
        check=pin,
        population=refs["population"],
        exposure=tally,
        images=images,
        files=files,
        base=release.WEIGHT,
        **doc,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
