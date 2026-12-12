"""Learn local changes from book type to embedded drawings. No book data in fitting."""

from __future__ import annotations

from collections import Counter
import hashlib
import math
import os
from pathlib import Path
import random
import re
import sys
import time

import cv2
import numpy as np
import orjson
from PIL import Image
from PyQt5.QtCore import QPointF, QT_VERSION_STR
from PyQt5.QtGui import QFont, QFontInfo, QFontMetricsF, QImage, QPainter
from PyQt5.QtWidgets import QApplication
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.stream_codec import START, END, StreamCodec
from radial.stream_inline import Heat, STRIDE, REFERENCE, Paragraph
from research.stream_legend import ASSETS, ROOT, FONTROOT, EVIDENCE, sha, read, write
from research.stream_inline_material import PUBLIC, LOCAL, source_data, enclosure
from research.stream_mixture import file_rows, STORE

SEED = 172028
UPDATES = 6144
BATCH = 12
H, W = 100, 192
PINS = {
    "heritage/inventory.json": "b7a90486e1b727af716da82549da1423bfca611aa007d912953e70377db48fa2",
    "documents/wikipedia-zh.json": "525f13344f8e7e664ceb7f97cf7c21dd3749fa7182b5829e913a2c71091355e7",
    "inline/sources.json": "4fe83e786bd6f2b3af5aca92a7b88f5271072f5ebd46d01b759628f86b93a0c9",
}
FONTS = (
    ("Noto Sans CJK SC", "opentype/noto/NotoSansCJK-Regular.ttc"),
    ("Noto Serif CJK SC", "opentype/noto/NotoSerifCJK-Regular.ttc"),
    ("AR PL UKai CN", "truetype/arphic/ukai.ttc"),
    ("Noto Sans CJK SC", "opentype/noto/NotoSansCJK-Bold.ttc"),
    ("Droid Sans Fallback", "truetype/droid/DroidSansFallbackFull.ttf"),
)
WORK = ROOT / "heritage"
DETECTOR = "radial/stream_inline.py"
CONFIG = [
    "radial/stream_codec.py",
    "research/stream_mixture.py",
    DETECTOR,
    "research/stream_inline_material.py",
    "research/train_stream_inline.py",
]


def pins():
    for f, k in PINS.items():
        if sha(EVIDENCE / f) != k:
            raise ValueError("corpus receipt")
    source_data(PINS["inline/sources.json"])
    files = {f: sha(f) for f in CONFIG}
    for s, f in FONTS:
        files[f] = sha(FONTROOT / f)
    a = read(EVIDENCE / "heritage/inventory.json")
    for file in ("fit.bits", "fit.jsonl"):
        if sha(WORK / file) != a["files"][file]:
            raise ValueError("ink address")
    b = read(EVIDENCE / "documents/wikipedia-zh.json")
    for file in ("fit.idx", "fit.u16"):
        if sha(STORE / "wikipedia-zh" / file) != b["files"][file]:
            raise ValueError("text address")
    if sha(ASSETS / "bytes.json") != b["codec"]:
        raise ValueError("codec")
    return files


def wikipedia(docs):
    codec = StreamCodec.load(ASSETS / "bytes.json")
    rows, stream = file_rows("wikipedia-zh", "fit")
    library = []
    for row in rows[:docs]:
        start = int(row["position"])
        a = stream[start : start + int(row["size"])]
        assert a[0] == START and a[-1] == END
        text = codec.decode(a[1:-1].tolist())
        # Keep intact continuous spans, including punctuation. Exclude non-BMP
        # text from generated *type*, avoiding implicit OS font fallback.
        for s in re.findall(
            r"[\u3000-\u303f\u3400-\u9fff\uff01-\uff60 \u2010-\u2027A-Za-z0-9]{24,}", text
        ):
            if len(re.findall(r"[\u3400-\u9fff]", s)) * 2 >= len(s):
                library.append(s)
    if not library:
        raise ValueError("no fit prose")
    return library


def bank():
    locations = []
    groups = Counter()
    with (WORK / "fit.jsonl").open("rb") as f:
        for line in f:
            r = orjson.loads(line)
            locations.append((r["offset"], r["size"], r["source"]))
            groups[r["source"]] += 1
    if dict(groups) != read(EVIDENCE / "heritage/inventory.json")["counts"]["fit"]["sources"]:
        raise ValueError("training-only signs")
    return locations, np.memmap(WORK / "fit.bits", "u1", mode="r")


def font(face, px):
    result = QFont(FONTS[face][0])
    result.setBold(face == 3)
    result.setPixelSize(px)
    if QFontInfo(result).family() != FONTS[face][0]:
        raise ValueError("font substitution " + QFontInfo(result).family())
    return result


def canvas(w, h):
    image = QImage(w, h, QImage.Format_Grayscale8)
    image.fill(255)
    return image


def pixels(q):
    b = q.bits()
    b.setsize(q.sizeInBytes())
    return np.frombuffer(b, "u1").reshape(q.height(), q.bytesPerLine())[:, : q.width()].copy()


class Patches:
    def __init__(self, smoke):
        self.r = random.Random(SEED)
        self.noise = np.random.default_rng(SEED + 1)
        self.sentences = wikipedia(45 if smoke else 4096)
        self.letters = re.sub("[^\u4e00-\u9fff]+", "", "".join(self.sentences))
        self.places, self.raw = bank()
        self.usage = Counter()
        self.held = set()
        self.faces = {}
        for f in range(len(FONTS)):
            for em in range(18, 50):
                target = font(f, em)
                self.faces[(f, em)] = target, QFontMetricsF(target)

    def inline(self, face, ch):
        r = self.r
        for _ in range(20):
            if r.random() < 0.53:
                i = r.randrange(len(self.places))
                x, n, kind = self.places[i]
                a = 255 - np.unpackbits(self.raw[x : x + n]).reshape(int(math.sqrt(n * 8)), -1) * 255
                self.held.add(i)
            else:
                f = r.choice([i for i in range(len(FONTS)) if i != face])
                px = r.randint(26, 49)
                if not ("\u4e00" <= ch <= "\u9fff") or r.random() < 0.5:
                    ch = r.choice(self.letters)
                c = canvas(72, 72)
                p = QPainter(c)
                p.setFont(self.faces[(f, px)][0])
                p.drawText(QPointF(6, 54), ch)
                p.end()
                a = pixels(c)
                kind = "other print"
            box = enclosure(a < 175)
            if box is None:
                continue
            x, y, u, v = box
            if min(v - y, u - x) < 3 or not 0.26 < (u - x) / (v - y) < 2.55:
                continue
            self.usage[kind] += 1
            break
        else:
            raise ValueError("empty sign set")
        a = a[y:v, x:u]
        if r.random() < 0.58:
            a = np.where(a < r.randint(130, 230), 0, 255).astype("u1")
        if r.random() < 0.62:
            a = np.pad(
                a,
                ((r.randrange(3), r.randrange(3)), (r.randrange(3), r.randrange(3))),
                constant_values=255,
            )
        if r.random() < 0.68:
            h = r.randint(24, 52)
            w = max(5, round(h * a.shape[1] / a.shape[0] * r.uniform(0.85, 1.15)))
            a = cv2.resize(
                a, (w, h), interpolation=r.choice((cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_NEAREST))
            )
        if r.random() < 0.42:
            a = cv2.imdecode(
                cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, r.randint(45, 93)])[1], 0
            )
        return a

    def draw(self):
        r = self.r
        em = r.choice([r.randint(19, 38), r.randint(23, 36), 32, 32])
        face = r.choices(range(len(FONTS)), [40, 21, 12, 13, 14])[0]
        q = canvas(W, H)
        p = QPainter(q)
        font_, met = self.faces[face, em]
        p.setFont(font_)
        pitch = r.randint(round(1.14 * em), round(1.68 * em))
        bottom = r.randint(round(0.91 * em), round(1.34 * em))
        baselines = list(range(bottom, H + em, pitch))
        levels = [k for k, base in enumerate(baselines) if base <= H - 4]
        line = r.choice(levels) if r.random() < 0.78 else None
        # Some illustrations are adjacent. Include an occasional solitary line
        # with blank margins as well as densely set continuous text.
        solo = r.random() < 0.13
        images = []
        for k, base in enumerate(baselines):
            if solo and k != line and (line is not None or k != 0):
                continue
            txt = r.choice(self.sentences)
            i = r.randrange(len(txt) - 20)
            start = r.randint(-em, em // 2)
            x = float(start)
            if k == line:
                cut = r.randint(1, max(1, int(W / em) - 3))
                prefix = txt[i : i + cut]
                p.drawText(QPointF(x, base), prefix)
                x += met.horizontalAdvance(prefix)
                i += cut
                for j in range(1 + int(r.random() < 0.135)):
                    a = self.inline(face, txt[i])
                    i += 1
                    h = round(em * (r.uniform(0.74, 1.48) if r.random() < 0.52 else 1.0))
                    h = max(10, min(h, base - 1, pitch - 3))
                    w = round(h * a.shape[1] / a.shape[0])
                    if w > W - 3 - round(x) or w < 5:
                        break
                    x0 = round(x)
                    y0 = base - h + (r.randint(-2, round(0.1 * em)) if r.random() < 0.43 else 0)
                    if x0 < 0 or y0 < 0 or y0 + h > H:
                        break
                    inserted = cv2.resize(
                        a,
                        (w, h),
                        interpolation=r.choices(
                            [cv2.INTER_LINEAR, cv2.INTER_NEAREST, cv2.INTER_CUBIC, cv2.INTER_AREA],
                            [6, 1, 2, 1],
                        )[0],
                    )
                    region = enclosure(inserted < 180)
                    if not region:
                        break
                    sx, sy, u, v = region
                    images.append((x0, y0, inserted, [x0 + sx, y0 + sy, x0 + u, y0 + v]))
                    x = x0 + w
            p.drawText(QPointF(x, base), txt[i : i + 21])
        p.end()
        sample = pixels(q)
        for x, y, img, _ in images:
            h, w = img.shape
            sample[y : y + h, x : x + w] = img
        if r.random() < 0.19:
            sample = cv2.GaussianBlur(sample, (3, 3), r.uniform(0.38, 0.82))
        if r.random() < 0.24:
            sample = np.where(sample < r.randint(113, 208), 0, 255).astype("u1")
        elif r.random() < 0.10:
            sample = cv2.imdecode(
                cv2.imencode(".jpg", sample, [cv2.IMWRITE_JPEG_QUALITY, r.randint(60, 95)])[1], 0
            )
        sample = 1.0 - sample.astype("f") / 255
        if r.random() < 0.46:
            sample *= r.uniform(0.7, 1.0)
            sample += r.random() * 0.05
            if r.random() < 0.5:
                sample += self.noise.normal(0, r.random() * 0.027, sample.shape).astype("f")
        return sample.clip(0, 1), [b for *_, b in images]

    def batch(self):
        images = np.empty((BATCH, 1, H, W), "f")
        y = []
        reg = []
        for i in range(BATCH):
            img, boxes = self.draw()
            images[i, 0] = img
            self.usage["marked" if boxes else "plain"] += 1
            for x, t, right, end in boxes:
                cx, cy = (x + right) / (2 * STRIDE), (t + end) / (2 * STRIDE)
                y.append([i, int(cy), int(cx)])
                reg.append(
                    [
                        cx - int(cx) - 0.5,
                        cy - int(cy) - 0.5,
                        math.log((right - x) / REFERENCE),
                        math.log((end - t) / REFERENCE),
                    ]
                )
        return (
            torch.from_numpy(images),
            torch.tensor(y, dtype=torch.long).reshape(-1, 3),
            torch.tensor(reg).reshape(-1, 4),
        )


def loss(net, batch):
    images, coords, target = batch
    scores, rect = net(images)
    b, y, x = coords.T
    mask = torch.zeros_like(scores)
    mask[b, y, x] = 1.0
    halo = F.max_pool2d(mask[:, None], 3, 1, 1)[:, 0]
    p = scores.sigmoid()
    negative = (F.softplus(scores) * p.square() * (1.0 - halo * 0.90 - mask * 0.10)).sum()
    positive = (F.softplus(-scores[b, y, x]) * (1 - p[b, y, x]).square()).sum()
    scale = max(len(target), 1)
    size = F.smooth_l1_loss(rect[b, :, y, x], target, reduction="sum", beta=0.20)
    return (negative + positive + size * 0.80) / scale, torch.stack(
        [positive, negative, size]
    ).detach() / scale


def admit():
    if torch.get_num_threads() != 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU ownership")
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    if (cg / "memory.swap.max").read_text().strip() != "0" or int(
        (cg / "memory.max").read_text()
    ) > 4 * 2**30:
        raise ValueError("memory/swap cap")
    q, t = map(int, (cg / "cpu.max").read_text().split())
    if q > t:
        raise ValueError("core limit")
    return cg


def main(action):
    from safetensors.torch import load_file

    smoke = action == "admit"
    if action not in ("admit", "fit"):
        raise ValueError("expected admit or fit")
    cg = admit()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication([])
    torch.manual_seed(SEED)
    cv2.setNumThreads(1)
    start = time.perf_counter()
    files = pins()
    weights = LOCAL / "inline.safetensors"
    if weights.exists():
        raise FileExistsError("final detector already exists")
    if not smoke and (
        read(PUBLIC / "admit.json")["bindings"] != files or read(PUBLIC / "admit.json")["pins"] != PINS
    ):
        raise ValueError("need current admission")
    source = Patches(smoke)
    net = Heat().to(memory_format=torch.channels_last)
    parameters = sum(p.numel() for p in net.parameters())
    assert parameters <= 130000
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, fused=False)
    steps = 32 if smoke else UPDATES
    history = []
    means = torch.zeros(3)
    base = time.perf_counter()
    digest = hashlib.sha256()
    censused = 0
    for u in range(1, steps + 1):
        lr = (
            0.0032
            * min(1.0, (u + 10) / 266)
            * (0.09 + 0.91 * math.cos(math.pi * u / (UPDATES * 2)) ** 2)
        )
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        batch = source.batch()
        for v in batch:
            digest.update(v.numpy().tobytes())
        censused += len(batch[1])
        value, stat = loss(net, batch)
        means += stat
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0, error_if_nonfinite=True)
        optimizer.step()
        if u % (32 if smoke else 256) == 0:
            row = dict(
                update=u,
                seconds=time.perf_counter() - base,
                positive_negative_regression=(means / (32 if smoke else 256)).tolist(),
                lr=lr,
                boxes=censused,
            )
            print(row, flush=True)
            history.append(row)
            means.zero_()
    ready = Paragraph(net, 0.5)
    raster = Image.fromarray(((1.0 - batch[0][0, 0].numpy()) * 255).astype("u1"))
    expected = ready.candidates(raster)
    if smoke:
        sample = Image.new("L", (W * 3, H * 4))
        for i in range(BATCH):
            im = Image.fromarray(((1.0 - batch[0][i, 0].numpy()) * 255).astype("u1"))
            sample.paste(im, ((i % 3) * W, (i // 3) * H))
        sample.save(LOCAL / "admit.png")
        weights = LOCAL / "discard.safetensors"
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, weights)
    check = Heat()
    check.load_state_dict(load_file(weights))
    check.to(memory_format=torch.channels_last)
    assert Paragraph(check, 0.5).candidates(raster) == expected
    if smoke:
        weights.unlink()
    receipt = dict(
        qt=QT_VERSION_STR,
        torch=str(torch.__version__),
        pins=PINS,
        bindings=files,
        action=action,
        seed=SEED,
        updates=steps,
        parameters=parameters,
        examples=steps * BATCH,
        boxes=censused,
        wiki_span_count=len(source.sentences),
        wiki_han_count=len(source.letters),
        bitmap_draws_and_examples=dict(source.usage),
        distinct_art_draws=len(source.held),
        history=history,
        train_batch_sha256=digest.hexdigest(),
        single_restore=True,
        file=None
        if smoke
        else dict(weights=sha(weights), bytes=weights.stat().st_size, admit=sha(PUBLIC / "admit.json")),
        total_seconds=time.perf_counter() - start,
        peak=int((cg / "memory.peak").read_text()),
        swap=int((cg / "memory.swap.peak").read_text()),
        cpus=1,
        instance=bool(app),
    )
    path = PUBLIC / (action + ".json")
    write(path, receipt)
    print(action, sha(path), receipt["parameters"], receipt["total_seconds"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
