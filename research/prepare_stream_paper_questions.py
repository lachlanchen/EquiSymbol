"""Typeset a whole source paragraph, separately sealing pixels and true ink positions."""

from __future__ import annotations
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
from PIL import Image
from radial.stream_folio import size_ok
from research import reserve_stream_visual_selection as panel
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

ROOT = panel.HERE / "camera"
PUBLIC = panel.OUT / "camera"
DOC = PUBLIC / "material.json"
BRIEF = PUBLIC / "plan.md"
SCRIPT = "research/prepare_stream_paper_questions.py"
CODE = "3a5ef5f7147951e6f2166bdc8995ccfd993d17675059bf2965f5a013baea6c5f"
SOURCE = "88123410c809c6963e2e229edb4083029f119b58dce4bb35c377d892d9f5dff9"
PAGES = ROOT / "images"
CONDITIONS = ("clean", "noisy")


def digest(data):
    return sha256(data).hexdigest()


def signatures():
    assert sha(BRIEF) == CODE and sha(panel.REPORT) == SOURCE
    face = panel.marks.REGULAR
    assert sha(panel.marks.FONTS / face[0]) == face[1]
    return {
        str(p): sha(p)
        for p in [
            SCRIPT,
            BRIEF,
            panel.REPORT,
            "research/reserve_stream_visual_selection.py",
            "research/marks_stream_visual_selection.py",
            "radial/stream_folio.py",
        ]
    }


class Printer:
    def __init__(self):
        self.f = panel.marks.Face("eval").font
        self.letter = lru_cache(maxsize=16384)(self._letter)

    def _letter(self, c):
        step = int(round(self.f.getlength(c) if not c.isspace() else self.f.getlength(" ")))
        if c.isspace():
            return step, 0, 0, None
        src, d = self.f.getmask2(c, mode="L", anchor="ls")
        mask = np.frombuffer(bytes(src), dtype=np.uint8).reshape(src.size[::-1])
        assert mask.size and mask.max()
        return step, d[0], d[1], mask

    def lines(self, text, limit=924):
        marks = list(map(self.letter, text))
        n = len(marks)
        i = 0
        while i < n:
            last = None
            j = i
            x = 0
            while j < n:
                if text[j] in "\r\n":
                    j += 1
                    break
                k = marks[j][0]
                if x + k > limit:
                    j = last if last is not None else j
                    break
                if text[j].isspace():
                    last = j + 1
                x += k
                j += 1
            assert j > i
            yield i, marks[i:j]
            i = j

    def paint(self, text):
        lines = list(self.lines(text))
        w, h = 924 + 48, len(lines) * 43 + 48
        assert size_ok(w, h)
        ink = np.zeros((h, w), dtype=np.uint8)
        support = []
        owners = []
        for sid, (start, letters) in enumerate(lines):
            cursor = 24
            base = 24 + sid * 43 + 32
            for k, (dx, off, v, alpha) in enumerate(letters):
                x, y = cursor + off, base + v
                cursor += dx
                if alpha is None:
                    continue
                box = ink[y : y + alpha.shape[0], x : x + alpha.shape[1]]
                assert box.shape == alpha.shape
                np.maximum(box, alpha, out=box)
                rows, cols = np.where(alpha >= min(128, int(alpha.max())))
                support.append(((y + rows) * w + (x + cols)).astype("<i4"))
                owners.append(np.full(len(rows), start + k, dtype="<i4"))
        return 255 - ink, np.concatenate(support), np.concatenate(owners), len(lines)


def editions(im):
    f = BytesIO()
    Image.fromarray(im).save(f, "PNG")
    clean = f.getvalue()
    seed = int(digest(clean)[:16], 16)
    rng = np.random.Generator(np.random.PCG64(seed))
    smooth = cv2.GaussianBlur(im.astype(np.float32), (5, 5), 0.82)
    factor = np.linspace(0.66, 1.02, im.shape[1], dtype=np.float32)[None, :]
    transformed = np.clip(np.rint(6 + smooth * factor + rng.normal(0, 5, im.shape)), 0, 255).astype(
        np.uint8
    )
    f = BytesIO()
    Image.fromarray(transformed).save(f, "JPEG", quality=70)
    return clean, f.getvalue()


def ink_book(where, labels, shape):
    a = BytesIO()
    np.savez_compressed(a, position=where, owner=labels, shape=np.array(shape, dtype="<i4"))
    return a.getvalue()


def verified(pin):
    """No layout material or passage transcript is returned to the inference process."""
    if not pin or sha(DOC) != pin:
        raise ValueError("Need the exact release of print inputs")
    card = read(DOC)
    assert signatures() == card["signatures"]
    for p in ("images.zip", "questions.json"):
        assert sha(PAGES / p) == card["files"][p]
    inputs = read(PAGES / "questions.json")
    assert len(inputs) == 172
    assert all(set(r) == {"id", "questions", "images"} and len(r["questions"]) == 2 for r in inputs)
    return inputs


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert pin == SOURCE and not PAGES.exists() and not DOC.exists()
    records = [x for x in panel.inputs(SOURCE) if x["track"] == panel.FRESH]
    assert len(records) == 172
    assert len({r["family"] for r in records}) == 172
    j = Printer()
    sign = signatures()
    ROOT.mkdir(exist_ok=True)
    public = []
    requests = []
    totals = {lang: Counter() for lang in panel.LANGS}
    with TemporaryDirectory(dir=ROOT) as folder:
        out = Path(folder)
        with ZipFile(out / "images.zip", "w") as z, ZipFile(out / "geometry.zip", "w") as v:
            added = set()
            for r in records:
                im, where, labels, n = j.paint(r["context"])
                x = ink_book(where, labels, im.shape)
                raw = editions(im)
                names = {}
                for key, data in zip(CONDITIONS, raw, strict=True):
                    tag = digest(data)
                    names[key] = tag
                    assert tag not in added
                    added.add(tag)
                    z.writestr(ZipInfo(tag), data)
                v.writestr(ZipInfo(digest(x)), x)
                measured = dict(
                    articles=1,
                    questions=2,
                    characters=r["length"],
                    ink_chars=len(set(labels)),
                    lines=n,
                    ink_pixels=len(where),
                    pixels=im.size,
                )
                totals[r["language"]].update(measured)
                public.append(
                    dict(
                        id=r["index"],
                        family=r["family"],
                        images=names,
                        language=r["language"],
                        source=r["passage"],
                        queries=r["queries"],
                        geometry=digest(x),
                        counts=measured,
                    )
                )
                requests.append(dict(id=r["index"], images=names, questions=r["questions"]))
        write(out / "questions.json", requests)
        with ZipFile(out / "images.zip") as z, ZipFile(out / "geometry.zip") as v:
            assert len(z.namelist()) == 344 and len(v.namelist()) == 172
            for name in z.namelist():
                payload = z.read(name)
                assert digest(payload) == name
                with Image.open(BytesIO(payload)) as picture:
                    assert not picture.getexif() and picture.mode == "L"
                    picture.load()
            for name in v.namelist():
                assert digest(v.read(name)) == name
        files = {k.name: sha(k) for k in out.iterdir()}
        assert signatures() == sign
        out.rename(PAGES)
    result = dict(
        signatures=sign,
        files=files,
        roster=public,
        totals={k: dict(v) for k, v in totals.items()},
        font=panel.marks.REGULAR[1],
        runtime=receipt(cg, t),
    )
    write(DOC, result)
    assert verified(sha(DOC)) == requests
    print("made", sha(DOC), result["totals"], result["runtime"])


if __name__ == "__main__":
    main(*sys.argv[1:])
