"""Train three question encoders against the same sequences of visible addresses."""

import argparse
from collections import Counter, defaultdict
import math
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.stream_caption import CaptionReader
from radial.stream_raster import Tiles
from radial.stream_drawing import visual_keys, events, Question, PARAMS
from radial.stream_unified import MOUNT, IDENTITY
from research.stream_pointer_sources import D, P, write, sha, read, acquire
from research.stream_caption_pages import labeled
from research.train_stream_column import expense
from research.drawing_cues import FONTS, sample, palette

LABELS = "d2e260f92f390709b5afd444b5a5d7ca99734d66919bbcf80982b30b735878d6"
QUIZ = "3c01e3b88b5688dc867cf0a2fb2e43ba59b88a8d1f5084a823675acf24381800"
FILE = P / "fit.json"
SCHEDULE = P / "schedule.json"
PLAN = D / "train.json"
MAP = D / "position.npz"
TILES = Path("models/glyph-stream/tiles")
SEED = 4521
STEPS = 4096
BATCH = 32
DEV = 1024


def links():
    if sha(P / "questions.json") != QUIZ or sha(MOUNT) != IDENTITY:
        raise ValueError("Predecessor input mismatch")
    return {
        str(p): sha(p)
        for p in (
            MOUNT,
            P / "questions.json",
            P / "plan.md",
            P / "fit.md",
            "research/train_stream_drawing.py",
            "research/drawing_cues.py",
            "radial/stream_drawing.py",
            "radial/stream_caption.py",
            "radial/stream_atlas.py",
            "radial/stream_field.py",
            "radial/stream_folio.py",
            "radial/stream_tape.py",
            "radial/stream_raster.py",
            "tests/test_stream_drawing.py",
            TILES / "manifest.json",
            TILES / "palette.bin",
        )
    }


def vocabulary():
    return read(Path(MOUNT))["caption"]


def feature_matrix(source, net):
    mats = []
    for row, marks in source:
        image = acquire(row)
        keys = visual_keys(net, image, [box for box, s in marks])
        mats.append(keys.numpy())
    return mats


def typical(train):
    """Stronger position control with a length-specific prior."""
    dim = train[0].shape[1]
    data = np.empty((16, 16, dim), "f4")
    data[:] = np.concatenate(train).mean(0)
    for length in range(1, 17):
        same = [x for x in train if len(x) == length]
        if same:
            data[length - 1, :length] = np.mean(same, 0)
        else:
            for j in range(length):
                data[length - 1, j] = np.mean([a[int((j + 0.5) * len(a) / length)] for a in train], 0)
    return data


def ledger(path, rows, dev):
    raw = np.random.Generator(np.random.PCG64(SEED + int(dev)))
    cases = [sample(raw, rows, i, dev) for i in range(DEV if dev else STEPS * BATCH)]
    alpha = sorted(set("".join(x.question for x in cases)))
    with path.open("xb") as f:
        for q in cases:
            f.write(json.dumps(q, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    return dict(
        rows=len(cases),
        sha256=sha(path),
        alphabet=alpha,
        distinct=len(set(x.question for x in cases)),
        longest=max(len(x.question) for x in cases),
        languages=Counter(x.language for x in cases),
        types=Counter(x.kind for x in cases),
        lengths=Counter(len(x.targets) for x in cases),
    )


def schedule():
    t, c = time.perf_counter(), time.process_time()
    binds = links()
    if SCHEDULE.exists() or PLAN.exists():
        raise FileExistsError(PLAN)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    spec = read(Path(MOUNT))
    caption = CaptionReader.load(spec["assets"]["caption"]["file"], vocabulary())
    summaries = {}
    features = {}
    for part in ("fit", "dev"):
        pages = list(labeled(part, LABELS))
        controls = [[name for box, name in ann] for _, ann in pages]
        f = D / (part + "-requests.jsonl")
        summary = ledger(f, controls, part == "dev")
        print(part, summary["rows"], summary["distinct"], summary["types"], len(summary["alphabet"]))
        summaries[part] = summary
        matrix = feature_matrix(pages, caption.net)
        for i, v in enumerate(matrix):
            features[part + str(i)] = v
        if part == "fit":
            features["means"] = typical(matrix)
    letters = summaries["fit"]["alphabet"]
    write(PLAN, dict(letters=letters, records=summaries))
    with MAP.open("xb") as f:
        np.savez(f, **features)
    data = dict(
        bindings=binds,
        seed=SEED,
        steps=STEPS,
        batch=BATCH,
        plan=sha(PLAN),
        records={p: {k: v for k, v in row.items() if k != "alphabet"} for p, row in summaries.items()},
        counts={p: len(row["alphabet"]) for p, row in summaries.items()},
        matrix=sha(MAP),
        fonts=[dict(name=Path(f).name, sha256=sha(f)) for f in FONTS],
        cost=expense(t, c),
    )
    write(SCHEDULE, data)
    print("Schedule", sha(SCHEDULE))


def verify(pin):
    if not pin or sha(SCHEDULE) != pin:
        raise ValueError("Missing training schedule")
    o = read(SCHEDULE)
    if o["bindings"] != links() or o["plan"] != sha(PLAN) or o["matrix"] != sha(MAP):
        raise ValueError("Wrong training bank")
    if [sha(f) for f in FONTS] != [z["sha256"] for z in o["fonts"]]:
        raise ValueError("Rerendering changed")
    return o


class Batches:
    def __init__(self, summary):
        self.dim = len(vocabulary()["labels"])
        alpha = read(PLAN)["letters"]
        self.words = len(alpha) + 1
        codec = {s: i for i, s in enumerate(alpha, 1)}
        dev = sorted(set(read(PLAN)["records"]["dev"]["alphabet"]) - set(alpha))
        self.rx = palette(alpha + dev, Tiles.load())
        lookup = {s: i for i, s in enumerate(alpha + dev, 1)}
        self.tables = {}
        self.rng = np.random.default_rng(SEED + 3)
        with np.load(MAP, allow_pickle=False) as z:
            for part in ("fit", "dev"):
                path = D / (part + "-requests.jsonl")
                if sha(path) != summary["records"][part]["sha256"]:
                    raise ValueError("Different order")
                controls = []
                key = 0
                while part + str(key) in z.files:
                    controls.append(z[part + str(key)])
                    key += 1
                lengths = defaultdict(int)
                batches = []
                keys = []
                with path.open("rb") as f:
                    for line in f:
                        q, i, order, targets, lang, kind = json.loads(line)
                        assert all(0 < e < 2 + len(order) for e in targets)
                        lengths[len(q)] += 1
                        keys.append((q, i, order, targets))
                        if len(keys) == BATCH:
                            batches.append(self.create(keys, lookup, controls))
                            keys.clear()
                assert not keys
                self.tables[part] = batches
                print("Glyphs", part, sum(k * n for k, n in lengths.items()), "batches", len(batches))
        assert self.tables["fit"][-1][1].shape[0] == BATCH and self.words == len(codec) + 1

    def create(self, keys, lookup, controls):
        lengths = np.array([len(x[0]) for x in keys])
        names = np.zeros((len(keys), max(lengths)), "i8")
        table = np.zeros((len(keys), 10, self.dim + 2), "f4")
        valid = np.zeros((len(keys), 10), bool)
        targets = []
        for i, (q, k, order, t) in enumerate(keys):
            names[i, : len(q)] = [lookup[ch] for ch in q]
            n = len(order) + 2
            valid[i, :n] = True
            table[i, 0, 0] = table[i, 1, 1] = 1.0
            table[i, 2:n, 2:] = controls[k][order]
            targets.append(tuple(t))
        sizes = np.array([len(r) for r in targets])
        dst = np.array([i for x in targets for i in x], dtype=np.int64)
        return (
            names,
            torch.from_numpy(lengths),
            torch.from_numpy(table),
            torch.from_numpy(valid),
            torch.from_numpy(dst),
            torch.from_numpy(sizes),
            targets,
        )

    def images(self, names, mode, dev):
        if mode != "ink":
            return torch.from_numpy(np.where(names < self.words, names, 0))
        if dev:
            return torch.from_numpy(self.rx[0, names])
        # Mix authentic typed appearance with another print face. A one-pixel
        # displacement is shared by an entire line. Padding never supplies ink.
        g = self.rng
        f = g.integers(len(self.rx), size=(BATCH, 1))
        f[g.random((BATCH, 1)) < 0.48] = 0
        data = torch.from_numpy(self.rx[f, names])
        if g.random() < 0.48:
            data = torch.roll(data, tuple(map(int, g.integers(-1, 2, size=2))), (-2, -1))
        if g.random() < 0.38:
            scale = torch.from_numpy(g.uniform(0.75, 1.22, (BATCH, 1, 1, 1)).astype("f4"))
            data = (data * scale).clamp(0, 1)
        if g.random() < 0.18:
            # Create slight variable bearing and scale differences.
            factor = torch.from_numpy(g.uniform(0.91, 1.13, (BATCH, 1, 1)).astype("f4"))
            aff = F.pad(torch.eye(2)[None] * factor, (0, 1))
            grid = F.affine_grid(aff, data.shape, align_corners=False)
            data = F.grid_sample(data, grid, align_corners=False)
        return data

    def forward(self, model, row, dev):
        names, lengths, keys, mask, *_ = row
        x = self.images(names, model.mode, dev)
        q = model(x, lengths)
        score = torch.bmm(q, keys.transpose(1, 2))
        return score.masked_fill(~mask[:, None, :], -100.0)


@torch.inference_mode()
def score(model, b):
    model.eval()
    full = empty = other = 0
    counts = Counter()
    for row in b.tables["dev"]:
        pred = b.forward(model, row, True).argmax(-1).tolist()
        for out, n, targets in zip(pred, row[1].tolist(), row[-1], strict=True):
            seq = events(out[:n])
            counts[len(seq)] += 1
            full += int(seq == targets)
            empty += int(seq == targets == ())
            other += int(not targets)
    return dict(correct=full, total=DEV, empty=empty, absent=other, returned=counts)


def learn(batches, mode):
    base, clock = time.perf_counter(), time.process_time()
    torch.manual_seed(SEED)
    m = Question(mode, batches.dim, 0 if mode == "ink" else batches.words)
    # Equal starting weights in all shared temporal parameters.
    torch.manual_seed(SEED + 1)
    for parent in (m.scale, m.blocks, m.final):
        for layer in parent.modules():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
    with torch.no_grad():
        m.final[-1].bias[0] = 2.5
    opt = torch.optim.AdamW(m.parameters(), weight_decay=0.015, foreach=True)
    best = None
    history = []
    losses = []
    for step, row in enumerate(batches.tables["fit"], 1):
        n, lengths, keys, mask, target, sizes, _ = row
        m.train()
        eta = 0.003 * min(1.0, step / 128) * (0.10 + 0.90 * 0.5 * (1 + math.cos(step * math.pi / STEPS)))
        opt.param_groups[0]["lr"] = eta
        opt.zero_grad(set_to_none=True)
        y = batches.forward(m, row, False)
        loc = (
            F.ctc_loss(
                y.transpose(0, 1).log_softmax(-1),
                target,
                lengths,
                sizes,
                reduction="sum",
                zero_infinity=False,
            )
            / BATCH
        )
        if not loc.isfinite():
            raise ArithmeticError("Non-finite CTC loss")
        loc.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loc.detach()))
        if step % 256 == 0:
            print(mode, step, float(np.mean(losses[-256:])), round(time.perf_counter() - base, 1))
        if step % 1024 == 0:
            v = dict(step=step, ctc=float(np.mean(losses[-1024:])), **score(m, batches))
            history.append(v)
            print("dev", mode, v)
            if not best or v["correct"] > best["correct"]:
                best = v
                tmp = D / (mode + ".tmp")
                save_file(m.state_dict(), tmp)
                tmp.replace(D / (mode + ".safetensors"))
    assert step == STEPS
    path = D / (mode + ".safetensors")
    return dict(
        mode=mode,
        parameters=sum(p.numel() for p in m.parameters()),
        input_parameters=sum(p.numel() for p in m.initial.parameters()),
        state=sha(path),
        bytes=path.stat().st_size,
        history=history,
        decision=best,
        dim=batches.dim,
        words=m.words,
        cost=expense(base, clock),
    )


def train(pin):
    base, c = time.perf_counter(), time.process_time()
    if FILE.exists() or any((D / (m + ".safetensors")).exists() for m in PARAMS):
        raise FileExistsError("Do not replace trained weights")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    batches = Batches(verify(pin))
    arm = {}
    for mode in PARAMS:
        arm[mode] = learn(batches, mode)
        write(D / (mode + ".json"), arm[mode])
    verify(pin)
    write(FILE, dict(schedule=pin, bindings=links(), arms=arm, cost=expense(base, c)))
    print("FIT", sha(FILE))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    a = p.parse_args()
    if a.mode == "schedule":
        schedule()
    else:
        train(a.mode)
