"""A document locator for evaluation. None of its output text reaches the model."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from PIL import Image
import pyarrow.parquet as pq

from . import course, reserve as r, study as s
from .study import c

PHOTOS = "scenes.zip"
CASES = "located.jsonl.gz"
NOTES = "regions.jsonl.gz"
TESS = Path("/usr/bin/tesseract")
TRAIN = Path("/usr/share/tesseract-ocr/5/tessdata/eng.traineddata")
ZOOM = 2


@dataclass(frozen=True)
class Word:
    order: int
    line: tuple
    key: str
    box: tuple


def read_words(record, scale=ZOOM):
    words = []
    for row in record.decode().splitlines()[1:]:
        cells = row.split("\t", 11)
        if cells[0] != "5" or len(cells) != 12:
            continue
        run = course.norm(cells[11])
        if not run:
            continue
        x, y, w, h = map(int, cells[6:10])
        if not min(w, h) > 0:
            continue
        box = (
            x // scale,
            y // scale,
            (x + w + scale - 1) // scale,
            (y + h + scale - 1) // scale,
        )
        words.append(Word(len(words), tuple(map(int, cells[1:5])), run, box))
    return words


def observe(page):
    layer = page.convert("RGBA")
    paper = Image.new("RGB", page.size, "white")
    paper.paste(layer, mask=layer.getchannel("A"))
    # The view used to place the annotation may be enlarged. The crop always
    # comes directly from the supplied image, with all colour channels intact.
    data = BytesIO()
    paper.resize(
        (page.width * ZOOM, page.height * ZOOM), Image.Resampling.BICUBIC
    ).save(data, "PPM")
    try:
        proc = subprocess.run(
            [
                str(TESS),
                "stdin",
                "stdout",
                "--tessdata-dir",
                str(TRAIN.parent),
                "-l",
                "eng",
                "--psm",
                "3",
                "tsv",
            ],
            input=data.getvalue(),
            capture_output=True,
            timeout=43,
            env=dict(os.environ, OMP_THREAD_LIMIT="1", OMP_NUM_THREADS="1"),
        )
    except subprocess.TimeoutExpired:
        return "time", [], None
    if proc.returncode:
        return "rejected", [], c.digest(proc.stderr)
    return "read", read_words(proc.stdout), c.digest(proc.stdout)


def expand(box, pad, size):
    x, y, right, bottom = box
    return (
        max(0, x - pad),
        max(0, y - pad),
        min(size[0], right + pad),
        min(size[1], bottom + pad),
    )


def crosses(box, other):
    x, y, right, bottom = box
    i, j, r, b = other
    return x < r and i < right and y < b and j < bottom


class Index:
    def __init__(self, words, size):
        self.words = words
        self.size = size
        self.text = "".join(w.key for w in words)
        self.at = {0: 0}
        offset = 0
        for pos, w in enumerate(words):
            offset += len(w.key)
            self.at[offset] = pos + 1

    def locate(self, prompt):
        part = course.norm(prompt)
        i = self.text.find(part)
        if i < 0 or not part:
            return "absent", None
        if self.text.find(part, i + 1) >= 0:
            return "ambiguous", None
        j = i + len(part)
        if not (i in self.at and j in self.at):
            return "partial", None
        start, end = self.at[i], self.at[j]
        chosen = self.words[start:end]
        lines = {w.line for w in chosen}
        neighbours = self.words[:start] + self.words[end:]
        # The full selected runs must fit in an uncontaminated rectangle.
        left, top, right, bottom = zip(*(w.box for w in chosen))
        bb = min(left), min(top), max(right), max(bottom)
        whole = not any(w.line in lines for w in neighbours)
        for margin in [5, 4, 3, 2, 1, 0] if whole else [3, 2, 1, 0]:
            rect = expand(bb, margin, self.size)
            if any(crosses(rect, w.box) for w in neighbours):
                continue
            if min(rect[2] - rect[0], rect[3] - rect[1]) < 2:
                return "tiny", None
            assert "".join(w.key for w in chosen) == part
            return "enclosed", dict(
                box=rect,
                words=[start, end],
                whole=whole,
                lines=len(lines),
                margin=margin,
                characters=len(part),
                underlying=c.digest(part),
            )
        return "adjacent", None


def enroll(path, groups, archive):
    summary = Counter()
    matches = Counter()
    entries = []
    notes = []
    seen = set()
    raw = pq.ParquetFile(path)
    for idx, batch in enumerate(raw.iter_batches(batch_size=1, use_threads=False)):
        doc = batch.to_pylist()[0]
        group = c.digest(doc["document_id"])
        assert group not in seen
        seen.add(group)
        summary["documents"] += 1
        available = bool(doc["source_available"])
        summary["flag_available"] += int(available)
        if group not in groups:
            summary["no_prompt"] += 1
            continue
        image = doc["image"]
        if not available or not image or not image["bytes"]:
            summary["unavailable"] += 1
            continue
        data = image["bytes"]
        photo = c.digest(data)
        with Image.open(BytesIO(data)) as page:
            assert page.mode in ("RGB", "RGBA") and max(page.size) <= 16000
            status, words, transcript = observe(page)
            summary[status] += 1
            index = Index(words, page.size)
            checks = []
            for row in sorted(groups[group], key=lambda v: v["order"]):
                event, region = (
                    index.locate(row["prompt"]) if status == "read" else (status, None)
                )
                matches[event] += 1
                checks.append(
                    dict(key=row["key"], order=row["order"], event=event, region=region)
                )
            notes.append(
                dict(
                    index=idx,
                    group=group,
                    page=photo,
                    size=page.size,
                    mode=page.mode,
                    tsv=transcript,
                    outcome=status,
                    checks=checks,
                )
            )
            ok = [(z, v) for z, v in enumerate(checks) if v["region"]]
            if ok:
                # Eligible segments are ranked by frozen hash, without a view
                # of the reader. Prefer complete lines when framing a run.
                z, hit = ok[0]
                region = hit["region"]
                prompt = next(v for v in groups[group] if v["key"] == hit["key"])
                assert z == min(p for p, _ in ok)
                piece = page.crop(region["box"])
                out = BytesIO()
                piece.save(out, "PNG")
                with Image.open(BytesIO(out.getvalue())) as actual:
                    assert (
                        actual.mode == page.mode
                        and actual.size == piece.size
                        and actual.tobytes() == piece.tobytes()
                    )
                key = c.digest(out.getvalue())
                archive.writestr(ZipInfo(key + ".png"), out.getvalue())
                summary["whole_lines" if region["whole"] else "selected_words"] += 1
                entries.append(
                    dict(
                        **prompt,
                        photo=key,
                        width=piece.width,
                        height=piece.height,
                        original=photo,
                        origin=idx,
                        region=region,
                    )
                )
            if len(notes) % 10 == 1:
                print("documents", len(notes), "located", len(entries), flush=True)
    summary["not_in_archive"] = len(groups.keys() - seen)
    return sorted(entries, key=lambda v: v["order"]), notes, summary, matches


def main(pin):
    t, b = s.begin(
        "photos",
        s.R / "locate.py",
        s.R / "course.py",
        s.R / "reserve.py",
        TESS,
        TRAIN,
        c.check(s.path("reservation"), pin),
    )
    parent = s.read("reservation", pin)
    groups = defaultdict(list)
    for x in s.rows(parent, r.WIDE):
        groups[x["group"]].append(x)
    assert len(groups) == parent["available"]["documents"]
    cases = []
    notes = []
    summary = {}
    matches = {}

    def take(fp):
        with ZipFile(fp, "w", compression=ZIP_STORED) as archive:
            entries, ledger, info, outcomes = enroll(
                c.check(s.SCREEN, s.IMAGES), groups, archive
            )
            summary.update(info)
            matches.update(outcomes)
            cases.extend(entries)
            notes.extend(ledger)

    hashes = {PHOTOS: c.install(s.W / PHOTOS, take)}
    assert len(set(x["photo"] for x in cases)) == len(cases)
    swap = r.donors(cases)
    for k in cases:
        k["donor"] = swap.get(k["key"])
    hashes[CASES] = c.rows(s.W / CASES, cases)
    hashes[NOTES] = c.rows(s.W / NOTES, notes)
    version = subprocess.check_output([str(TESS), "--version"]).decode().splitlines()[0]
    assert len(cases) == r.counts(cases)["documents"]
    print(version, summary, matches, r.counts(cases), flush=True)
    s.finish(
        "photos",
        t,
        b,
        reservation=pin,
        images=s.IMAGES,
        files=hashes,
        version=version,
        census=summary,
        segments=matches,
        selected=r.counts(cases),
        cases=r.share(cases),
        enough=len(cases) >= 24,
        scale=ZOOM,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
