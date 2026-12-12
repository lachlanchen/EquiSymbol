"""Continue the print filter on the strongest distractors found in new synthetic type.

All book images and associated transcriptions are excluded from training.
The old filter ranks mistakes. Only the filter weights, never the thresholds
or centre model, are updated here.
"""

from __future__ import annotations
from collections import Counter
import hashlib
import math
import os
import random
import sys
import time
import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from PyQt5.QtCore import QPointF, Qt, QRectF
from PyQt5.QtGui import QFont, QFontInfo, QPainter, QImage, QFontMetricsF
from PyQt5.QtWidgets import QApplication
from safetensors.torch import save_file
from radial.stream_inline import iou
from radial.stream_print import tiles, FLOOR, Verified
from research.stream_legend import FONTROOT, read, sha, write
from research.train_stream_inline import admit, Patches, font
from research.train_stream_print import english, alternate, signatures as previous, W, H
from research.stream_inline_material import digest, enclosure, LOCAL as ROOT, PUBLIC as RESULT
from research.emit_stream_print import restore
from research.emit_stream_inline import receipt

PUBLIC = RESULT / "contrast"
LOCAL = ROOT / "contrast"
FIT = PUBLIC / "fit.json"
TRIAL = PUBLIC / "preflight.json"
CHECK = LOCAL / "filter.safetensors"
IMAGES = LOCAL / "art.json"
OLD = "5d1598abb0d77c9cf2dccd947d42d496f239ad8a32d993dec31be527115d8710"
PLAN = "6bcfde56feea84c559053e556a5a5a2e8174e46a30139386ac4d9a9e7c9fe9c1"
COUNT = 32768
STEPS = 6144
SEED = 911102
DEV = SEED + 111
LATIN = (
    "Liberation Serif",
    "Liberation Serif",
    "Liberation Serif",
    "Liberation Sans",
    "DejaVu Serif",
    "DejaVu Sans",
    "Liberation Mono",
)
HAN = ("AR PL UMing CN", "AR PL UMing CN", 0, 0, 1, 1, 2, 3, 4)


def signatures():
    if sha(PUBLIC / "plan.md") != PLAN:
        raise ValueError("unregistered")
    sources = [
        "research/train_stream_contrast.py",
        "research/emit_stream_print.py",
        "research/emit_stream_inline.py",
        "tests/test_train_stream_contrast.py",
    ]
    ext = [
        "arphic/uming.ttc",
        "liberation/LiberationMono-Regular.ttf",
        "liberation/LiberationSerif-Italic.ttf",
        "liberation/LiberationSans-Bold.ttf",
    ]
    return previous() | {f: sha(f) for f in sources} | {p: sha(FONTROOT / "truetype" / p) for p in ext}


def render(w, h, lines, f, art, start, extent, smooth):
    out = QImage(w, h, QImage.Format_RGB32)
    out.fill(Qt.white)
    p = QPainter(out)
    try:
        p.setFont(f)
        metric = QFontMetricsF(f)
        for x, y, t, right in lines:
            p.drawText(QPointF(x - metric.horizontalAdvance(t) if right else x, y), t)
        if art is not None:
            a = np.ascontiguousarray(art)
            u = QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format_Grayscale8)
            if u.isNull():
                raise ValueError("invalid training tile")
            p.setRenderHint(QPainter.SmoothPixmapTransform, smooth)
            p.fillRect(QRectF(*start, *extent), Qt.white)
            p.drawImage(QRectF(*start, *extent), u)
    finally:
        p.end()
    raw = out.bits()
    raw.setsize(out.sizeInBytes())
    return np.frombuffer(raw, "u1").reshape(h, w, 4)[:, :, 0].copy()


def key(a):
    return digest(a.tobytes() + np.asarray(a.shape, "<u4").tobytes())


class Corpus:
    def __init__(self, mode, smoke=False):
        if mode not in ("fit", "dev", "smoke"):
            raise ValueError("only training and generated validation data")
        self.source = Patches(smoke)
        self.r = self.source.r = random.Random(dict(fit=SEED, dev=DEV, smoke=SEED - 1)[mode])
        self.en = english(32 if smoke else 2048)
        self.zh = self.source.sentences
        # Reserve separate fragment offsets. All come from the LM fit stream.
        if mode != "smoke":
            self.en = self.en[-3000:] if mode == "dev" else self.en[:-3000]
            self.zh = self.zh[-3000:] if mode == "dev" else self.zh[:-3000]
        assert min(len(self.en), len(self.zh)) > 0
        import fitz

        self.mupdf = [
            fitz.Font(fontname=face)
            for face in ["cjk", "times-roman", "times-bold", "helv", "Helvetica-Bold"]
        ]
        self.tally = Counter()
        self.seen = set()
        self.mode = mode

    def draw(self, latin=None, put=None, large=False):
        r = self.r
        if latin is None:
            latin = r.random() < 0.475
        if put is None:
            put = r.random() < 0.65
        fitz = not large and r.random() < 0.17
        w, h = (832, 316) if large else (W, H)
        n = round(w / (10 if latin else 18)) + 5
        source = self.en if latin else self.zh

        def string():
            if r.random() < 0.08:
                pool = (
                    "346390840557472109271661 ()![]‘’"
                    if latin
                    else "：！⑥⑦？（③）④【】《》◎·……，汉日山水五十金木『』"
                )
                return "".join(r.choices(pool, k=n))
            a = r.choice(source)
            at = r.randrange(max(1, len(a) - n))
            while len(a) < n + at:
                a += " " + r.choice(source)
            return a[at : at + n]

        size = r.choice([32, 32, r.randint(18, 44), r.randint(23, 37)])
        face = r.choice(LATIN if latin else HAN)
        t = self.tally
        t["latin" if latin else "chinese"] += 1
        t["fitz" if fitz else "qt"] += 1
        if isinstance(face, int):
            f = font(face, size)
        else:
            f = QFont(face)
            f.setPixelSize(size)
            if latin and r.random() < 0.12:
                if face == "Liberation Serif":
                    f.setItalic(True)
                elif face == "Liberation Sans":
                    f.setBold(True)
            if QFontInfo(f).family() != face:
                raise ValueError("unexpected font " + face)
        pitch = r.choice([round(size * r.uniform(1.12, 1.58)), round(QFontMetricsF(f).height())])
        baseline = r.randint(max(size + 7, 42), h - 14)
        lines = []
        for y in range(baseline - ((baseline + pitch) // pitch) * pitch, h + size, pitch):
            if y != baseline or not put:
                lines.append((r.randint(-size, 4), y, string(), False))
        art = None
        wh = None
        xy = None
        if put:
            tile = self.source.inline(
                face if isinstance(face, int) else r.randrange(5), r.choice(self.source.letters)
            )
            self.seen.add(key(tile))
            height = r.choice([size, int(r.uniform(0.74, 1.07) * size)])
            width = int(np.clip(round(height * tile.shape[1] / tile.shape[0]), 6, 72))
            x = r.randint(18, w - 19 - width)
            y = baseline - height + r.randint(-1, 2)
            wh = (width, height)
            xy = (x, y)
            lines.append((x - r.randint(0, 4), baseline, string(), True))
            lines.append((x + width + r.randint(0, 4), baseline, string(), False))
            art = tile
            if r.random() < 0.32:
                art = cv2.imdecode(
                    cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, r.randint(40, 96)])[1], 0
                )
        if fitz:
            a = alternate(lines, size, self.mupdf[r.randrange(1, 5) if latin else 0])
            if put:
                a[y : y + height, x : x + width] = cv2.resize(
                    art, wh, interpolation=r.choice([cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC])
                )
        else:
            a = render(w, h, lines, f, art, xy, wh, r.random() < 0.86)
        goal = None
        if put:
            placed = a[y : y + height, x : x + width]
            self.seen.add(key(placed))
            area = enclosure(placed < 180)
            if area is None:
                return self.draw(latin, put, large)
            goal = (area[0] + x, area[1] + y, area[2] + x, area[3] + y)
            t["inserted"] += 1
        q = r.random()
        if q < 0.12:
            a = np.where(a < r.randint(130, 200), 0, 255).astype("u1")
            t["binary"] += 1
        elif q < 0.16:
            a = cv2.GaussianBlur(a, (3, 3), r.uniform(0.35, 0.68))
            t["blur"] += 1
        elif q < 0.20:
            a = cv2.imdecode(
                cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, r.randint(63, 98)])[1], 0
            )
            t["lossy"] += 1
        return a, goal


def mine(base, g, n, start):
    hard = torch.empty(n * 4, 2, 48, 48, dtype=torch.uint8)
    real = torch.empty(n * 2, 2, 48, 48, dtype=torch.uint8)
    nh = nr = 0
    sample = None
    for i in range(n):
        raw, target = g.draw()
        p = base.detector.candidates(Image.fromarray(raw), floor=FLOOR)
        negatives = []
        ok = []
        for m in p:
            if target is None or iou(m.box, target) == 0:
                negatives.append(m)
            elif iou(m.box, target) >= 0.5:
                ok.append(m.box)
        g.tally["matches"] += int(bool(ok))
        if target is not None and (not ok or g.r.random() < 0.20):
            ok.append(target)
        if ok:
            keep = ok[:2]
            real[nr : nr + len(keep)] = tiles(raw, keep)
            nr += len(keep)
        if negatives:
            scored = base.score(raw, tuple(negatives))
            ranked = sorted(scored, key=lambda m: -m.probability)
            take = ranked[:3]
            if len(ranked) > 3:
                take.append(g.r.choice(ranked[3:]))
            hard[nh : nh + len(take)] = tiles(raw, [v.box for v in take])
            nh += len(take)
            g.tally["distractors"] += len(scored)
            g.tally["old_above_threshold"] += sum(m.probability >= base.threshold for m in scored)
        if sample is None and target is not None:
            sample = raw
        if (i + 1) % 2048 == 0:
            print("mined", i + 1, nh, nr, round(time.perf_counter() - start, 1), flush=True)
    if nh < n or nr < n // 3:
        raise ValueError("insufficient support")
    return hard[:nh], real[:nr], sample


def objective(out):
    # Hardest third of the 36 ordinary crops has additional total weight .25.
    bg = F.softplus(out[:36])
    fg = F.softplus(-out[36:])
    return bg.mean() * 0.50 + bg.topk(12).values.mean() * 0.25 + fg.mean() * 0.25


def update(filter_, neg, pos, count, start):
    rng = torch.Generator().manual_seed(SEED + 1)
    filter_.train()
    opt = torch.optim.AdamW(filter_.parameters(), lr=0.001, weight_decay=0.01)
    measures = []
    acc = torch.zeros(4)
    n = 0
    order = hashlib.sha256()
    for j in range(count):
        frac = (j + 1) / count
        mult = min((j + 1) / 64, 1) * (0.53 + 0.47 * math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = 0.001 * mult
        pairs = []
        for x, k in [(neg, 36), (pos, 12)]:
            ix = torch.randint(len(x), (k,), generator=rng)
            order.update(ix.numpy().astype("<u4").tobytes())
            pairs.append(x[ix])
        x = torch.cat(pairs)
        opt.zero_grad(set_to_none=True)
        result = filter_(x)
        loss = objective(result)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(filter_.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        acc += torch.stack(
            [
                loss.detach(),
                (result[:36] >= 0).float().mean(),
                (result[36:] < 0).float().mean(),
                result[:36].max().detach(),
            ]
        )
        n += 1
        if (j + 1) % 384 == 0 or j + 1 == count:
            log = dict(
                step=j + 1, loss_fp_fn_max=(acc / n).tolist(), elapsed=time.perf_counter() - start
            )
            print("update", log, flush=True)
            measures.append(log)
            acc.zero_()
            n = 0
    return measures, order.hexdigest()


def main(mode):
    if mode not in ("smoke", "fit"):
        raise ValueError("use smoke or fit")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication([])
    cv2.setNumThreads(1)
    cg = admit()
    start = time.perf_counter()
    out = TRIAL if mode == "smoke" else FIT
    if CHECK.exists() or out.exists():
        raise FileExistsError(out)
    pins = signatures()
    if mode == "fit" and read(TRIAL)["inputs"] != pins:
        raise ValueError("rerun smoke under current code")
    torch.manual_seed(SEED)
    old = restore(OLD)
    old.threshold = read(RESULT / "print" / "selection.json")["threshold"]["threshold"]
    before = sha(RESULT / "print" / "selection.json")
    n, s = (COUNT, STEPS) if mode == "fit" else (192, 12)
    g = Corpus(mode, mode == "smoke")
    neg, pos, raw = mine(old, g, n, start)
    first = old.model.output.weight.detach().clone()
    curve, ordering = update(old.model, neg, pos, s, start)
    old.model.eval()
    if torch.equal(old.model.output.weight, first):
        raise ValueError("update failed")
    banks = dict(
        ordinary=len(neg),
        drawings=len(pos),
        negative_sha=digest(neg.numpy().data),
        positive_sha=digest(pos.numpy().data),
    )
    test = old.both(Image.fromarray(raw))
    params = sum(p.numel() for p in old.model.parameters())
    if not app or params != 59133 or not test[1]:
        raise ValueError("bad training")
    files = {}
    if mode == "fit":
        LOCAL.mkdir(parents=True, exist_ok=True)
        save_file(old.model.state_dict(), CHECK)
        write(IMAGES, sorted(g.seen))
        files = dict(
            art=sha(IMAGES), weights=sha(CHECK), bytes=CHECK.stat().st_size, preflight=sha(TRIAL)
        )
        replay = Verified.load(old.detector, CHECK, threshold=old.threshold, expected=files["weights"])
        if replay.both(Image.fromarray(raw)) != test:
            raise ValueError("serialization")
    if (
        signatures() != pins
        or read(RESULT / "print" / "selection.json")["threshold"]["threshold"] != old.threshold
    ):
        raise ValueError("source changed")
    write(
        out,
        dict(
            inputs=pins,
            plan=PLAN,
            original=OLD,
            selection=before,
            seed=SEED,
            parameters=params,
            mode=mode,
            batches=s,
            patches=n,
            types=dict(g.tally),
            origins=dict(g.source.usage),
            bank=banks,
            order=ordering,
            curve=curve,
            files=files,
            cost=receipt(cg, start),
        ),
    )
    print("complete", sha(out), banks, read(out)["cost"])


if __name__ == "__main__":
    main(sys.argv[1])
