"""Train a print verifier from simulated compositor changes and actual detector errors."""

from __future__ import annotations
from collections import Counter
import hashlib
import math
import os
import random
import re
import sys
import time

import cv2
import fitz
import numpy as np
from PIL import Image
from PyQt5.QtCore import QPointF
from PyQt5.QtGui import QFont, QFontInfo, QPainter, QFontMetricsF
from PyQt5.QtWidgets import QApplication
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.stream_inline import Paragraph, iou
from radial.stream_print import PrintCheck, Verified, tiles, FLOOR
from research.train_stream_inline import Patches, font, canvas, pixels, pins, admit, W, H
from research.stream_inline_material import LOCAL as INK, PUBLIC as OLD, enclosure
from research.stream_legend import EVIDENCE, ASSETS, sha, read, write, FONTROOT
from research.stream_mixture import file_rows, STORE
from radial.stream_codec import START, END, StreamCodec

SEED = 773141
UPDATES = 4096
COUNT = 24576
BATCH = 48
BASE = "66113a9ad90715a21cafc2e4f5a79c72873c2784d5e51ec354f3b9e6e7615e7a"
REGISTERED = "61098031e28cbe21d8f3ee562b409774cda3eed2375ce57140717e03d551dee3"
WIKI = "05c6a5978b618233ccb39bbb49c2dbd07d299c2de5bbcf704285e2dd88d6c1e3"
PUBLIC = OLD / "print"
LOCAL = INK / "print"
WEIGHTS = LOCAL / "check.safetensors"
FILE = PUBLIC / "fit.json"
TRIAL = PUBLIC / "admission.json"


def signatures():
    if sha(OLD / "fit.json") != BASE or sha(PUBLIC / "plan.md") != REGISTERED:
        raise ValueError("bad study registration")
    out = pins()
    for p in ["radial/stream_print.py", "research/train_stream_print.py", "tests/test_stream_print.py"]:
        out[p] = sha(p)
    for p in [
        "liberation/LiberationSerif-Regular.ttf",
        "liberation/LiberationSerif-Bold.ttf",
        "liberation/LiberationSans-Regular.ttf",
        "dejavu/DejaVuSerif.ttf",
        "dejavu/DejaVuSans.ttf",
    ]:
        out[p] = sha(FONTROOT / "truetype" / p)
    english = EVIDENCE / "documents/wikipedia-en.json"
    if sha(english) != WIKI or not all(
        sha(STORE / "wikipedia-en" / name) == read(english)["files"][name]
        for name in ("fit.u16", "fit.idx")
    ):
        raise ValueError("training prose changed")
    return out


def first():
    if sha(OLD / "fit.json") != BASE:
        raise ValueError("wrong centre layer")
    return Paragraph.load(
        INK / "inline.safetensors",
        expected=read(OLD / "fit.json")["file"]["weights"],
        threshold=0.3219170570373535,
    )


def english(count):
    codec = StreamCodec.load(ASSETS / "bytes.json")
    rows, data = file_rows("wikipedia-en", "fit")
    examples = []
    for r in rows[:count]:
        a = int(r["position"])
        ids = data[a : a + int(r["size"])]
        assert ids[0] == START and ids[-1] == END
        s = codec.decode(ids[1:-1].tolist())
        examples.extend(re.findall(r"[ -~]{60,}", s))
    return examples


def typeset(lines, em, face, latin):
    q = canvas(W, H)
    p = QPainter(q)
    if latin:
        f = QFont(
            ("Liberation Serif", "Liberation Sans", "DejaVu Serif", "DejaVu Sans", "Liberation Serif")[
                face
            ]
        )
        f.setBold(face == 4)
        f.setPixelSize(em)
        if QFontInfo(f).family() != f.family():
            raise ValueError("font substitution")
    else:
        f = font(face, em)
    p.setFont(f)
    met = QFontMetricsF(f)
    for x, y, txt, right in lines:
        p.drawText(QPointF(x - met.horizontalAdvance(txt) if right else x, y), txt)
    p.end()
    return pixels(q)


def alternate(lines, em, f):
    with fitz.open() as doc:
        page = doc.new_page(width=W, height=H)
        w = fitz.TextWriter(page.rect)
        for x, y, s, right in lines:
            w.append((x - f.text_length(s, fontsize=em) if right else x, y), s, font=f, fontsize=em)
        w.write_text(page)
        a = page.get_pixmap(colorspace=fitz.csGRAY)
        return np.frombuffer(a.samples, dtype="u1").copy().reshape(H, W)


class Population:
    def __init__(self, smoke):
        self.source = Patches(smoke)
        self.r = self.source.r = random.Random(SEED)
        self.en = english(40 if smoke else 2048)
        self.mupdf = [
            fitz.Font(fontname=face) for face in ["cjk", "times-roman", "times-bold", "helv", "Helvetica-Bold"]
        ]
        self.report = Counter()
        self.seen = set()

    def draw(self):
        r = self.r
        latin = r.random() < 0.41
        alternate_render = r.random() < 0.22
        face = r.randrange(5)
        em = r.choice([32, 32, r.randint(19, 47), r.randint(22, 42)])

        def words():
            if latin:
                t = r.choice(self.en)
                start = r.randrange(len(t) - 40)
                return t[start : start + 40]
            if r.random() < 0.14:
                return "".join(
                    r.choice("☆，？『』③）（。……⑦［］—／《》：、..：！⑥AZ？；“”‥") for _ in range(18)
                )
            t = r.choice(self.source.sentences)
            start = r.randrange(len(t) - 19)
            return t[start : start + 19]

        picture = r.random() < 0.68
        bottom = r.randint(max(42, em + 3), 86)
        gap = int(r.uniform(1.2, 1.68) * em)
        lines = []
        if bottom - gap > 0:
            lines.append((r.randint(-em, 5), bottom - gap, words(), False))
        if bottom + gap - em < H:
            lines.append((r.randint(-em, 5), bottom + gap, words(), False))
        if picture:
            art = self.source.inline(face, r.choice(self.source.letters))
            self.seen.add(
                hashlib.sha256(art.tobytes() + np.asarray(art.shape, "<u4").tobytes()).hexdigest()
            )
            sy = int(np.clip(round(em * r.uniform(0.74, 1.23)), 15, bottom - 3))
            sx = int(np.clip(round(sy * art.shape[1] / art.shape[0]), 7, 70))
            x = r.randint(21, W - 22 - sx)
            y = bottom - sy + r.randint(-2, 2)
            # Some rasters have been printed and scanned before the whole
            # paragraph is rendered. Retain JPEG and uncompressed sources.
            if r.random() < 0.4:
                art = cv2.imdecode(
                    cv2.imencode(".jpg", art, [cv2.IMWRITE_JPEG_QUALITY, r.randint(35, 95)])[1], 0
                )
            art = cv2.resize(
                art,
                (sx, sy),
                interpolation=r.choice(
                    (
                        cv2.INTER_LINEAR,
                        cv2.INTER_LINEAR,
                        cv2.INTER_AREA,
                        cv2.INTER_CUBIC,
                        cv2.INTER_NEAREST,
                    )
                ),
            )
            lines.extend(
                [
                    (x - r.randrange(4), bottom, words()[-8:], True),
                    (x + sx + r.randrange(4), bottom, words(), False),
                ]
            )
        else:
            lines.append((r.randint(-em, 4), bottom, words(), False))
        if alternate_render:
            raw = alternate(lines, em, self.mupdf[r.randint(1, 4) if latin else 0])
        else:
            raw = typeset(lines, em, face, latin)
        self.report[("fitz" if alternate_render else "qt") + ("_latin" if latin else "_han")] += 1
        target = None
        if picture:
            raw[y : y + sy, x : x + sx] = art
            self.seen.add(
                hashlib.sha256(art.tobytes() + np.asarray(art.shape, "<u4").tobytes()).hexdigest()
            )
            region = enclosure(art < 180)
            if region is not None:
                i, j, q, h = region
                target = (i + x, j + y, q + x, h + y)
                self.report["inserted"] += 1
        p = r.random()
        if p < 0.07:
            raw = cv2.GaussianBlur(raw, (3, 3), r.uniform(0.32, 0.7))
        elif p < 0.14:
            raw = np.where(raw < r.randint(115, 210), 0, 255).astype("u1")
        elif p < 0.18:
            raw = cv2.imdecode(
                cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, r.randint(55, 93)])[1], 0
            )
        return raw, target


def mine(data, detector, total, start):
    cache = [[], []]
    sample = None
    for k in range(total):
        raw, goal = data.draw()
        boxes = detector.candidates(Image.fromarray(raw), floor=FLOOR)
        pos, neg = [], []
        for m in boxes:
            value = iou(m.box, goal) if goal else 0.0
            if value >= 0.5:
                pos.append(m.box)
            elif value < 0.05:
                neg.append(m.box)
        data.report["found"] += bool(pos)
        data.report["extra"] += len(neg)
        if goal is not None:
            # Include an actual inserted mark even if the main network misses.
            # No plain fragment overlapping an uncertain border is called type.
            if not pos or data.r.random() < 0.33:
                pos.append(goal)
            if boxes and sample is None:
                sample = raw.copy()
        hard = neg[:2] + data.r.sample(neg[2:], min(2, max(0, len(neg) - 2)))
        for i, m in enumerate((hard, pos)):
            if m:
                cache[i].append(tiles(raw, m))
        if not (k + 1) % 2048:
            print("mine", k + 1, dict(data.report), round(time.perf_counter() - start, 2), flush=True)
    values = tuple(torch.cat(rows) for rows in cache)
    if min(map(len, values)) < total * 0.25:
        raise ValueError("too few real proposals")
    return values, sample


def fit(net, bank, steps, start):
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    rng = torch.Generator().manual_seed(SEED + 1)
    totals = torch.zeros(3)
    window = 0
    history = []
    digest = hashlib.sha256()
    for i in range(steps):
        coef = (
            (i + 1) / 80 if i < 80 else 0.08 + 0.46 * (1 + math.cos(math.pi * (i - 79) / (steps - 80)))
        )
        opt.param_groups[0]["lr"] = 0.002 * coef
        chosen = []
        for j in range(2):
            picks = torch.randint(len(bank[j]), (32 if j == 0 else 16,), generator=rng)
            chosen.append(bank[j][picks])
            digest.update(picks.numpy().astype("<u4").tobytes())
        labels = torch.arange(BATCH) >= 32
        batch = torch.cat(chosen)
        opt.zero_grad(set_to_none=True)
        out = net(batch)
        loss = F.binary_cross_entropy_with_logits(out, labels.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        totals += torch.stack(
            (loss.detach(), (out[:32] >= 0).float().mean(), (out[32:] < 0).float().mean())
        )
        window += 1
        if (i + 1) % 256 == 0 or i + 1 == steps:
            rec = dict(
                step=i + 1,
                lr=opt.param_groups[0]["lr"],
                loss_fp_fn=(totals / window).tolist(),
                seconds=time.perf_counter() - start,
            )
            history.append(rec)
            print("fit", rec, flush=True)
            totals.zero_()
            window = 0
    return history, digest.hexdigest()


def main(mode):
    if mode not in ("preflight", "fit"):
        raise ValueError("use preflight or fit")
    smoke = mode == "preflight"
    cg = admit()
    start = time.perf_counter()
    out = TRIAL if smoke else FILE
    if out.exists() or WEIGHTS.exists():
        raise FileExistsError(out)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    cv2.setNumThreads(1)
    app = QApplication([])
    binding = signatures()
    if not smoke and read(TRIAL)["inputs"] != binding:
        raise ValueError("preflight inputs differ")
    LOCAL.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED)
    net = PrintCheck()
    learned = sum(p.numel() for p in net.parameters())
    if learned > 80000:
        raise ValueError("too many parameters")
    generator = Population(smoke)
    detector = first()
    samples = 256 if smoke else COUNT
    bank, sample = mine(generator, detector, samples, start)
    offsets = [hashlib.sha256(x.numpy().data).hexdigest() for x in bank]
    steps = 4 if smoke else UPDATES
    history, order = fit(net, bank, steps, start)
    dest = LOCAL / "preflight.safetensors" if smoke else WEIGHTS
    save_file(net.state_dict(), dest)
    model = Verified.load(detector, dest, expected=sha(dest), threshold=0.5)
    page = Image.fromarray(sample)
    if model.both(page) != Verified(detector, net, 0.5).both(page) or signatures() != binding:
        raise ValueError("changed release")
    drawings = sorted(generator.seen)
    artwork = LOCAL / "inserts.json"
    if not smoke:
        write(artwork, drawings)
    result = dict(
        action=mode,
        seed=SEED,
        inputs=binding,
        english=WIKI,
        base=BASE,
        plan=REGISTERED,
        requests=samples,
        counts=dict(generator.report),
        usage=dict(generator.source.usage),
        examples_per_batch=BATCH,
        steps=steps,
        parameters=learned,
        roster_lengths=list(map(len, bank)),
        hash=offsets,
        training=order,
        history=history,
        technology=dict(fitz=fitz.VersionBind, torch=str(torch.__version__)),
        examples_english=len(generator.en),
        examples_chinese=len(generator.source.sentences),
        drawings=len(drawings),
        restored=True,
        file=None
        if smoke
        else dict(
            weights=sha(dest), bytes=dest.stat().st_size, insertions=sha(artwork), trial=sha(TRIAL)
        ),
        session=bool(app),
        wall=time.perf_counter() - start,
        cpu=time.process_time(),
        peak=int((cg / "memory.peak").read_text()),
        swap=int((cg / "memory.swap.peak").read_text()),
    )
    if smoke:
        dest.unlink()
    write(out, result)
    print("complete", sha(out), result["roster_lengths"], result["wall"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
