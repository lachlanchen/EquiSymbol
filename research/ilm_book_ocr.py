"""Conventional OCR comparison with privileged query text on original pixels."""

from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
import os
import re
import subprocess
from research.ilm_book_addresses import encode, check, sha, bounds

EXE = Path("/usr/bin/tesseract")
ENG = Path("/usr/share/tesseract-ocr/5/tessdata/eng.traineddata")


def operator():
    out = subprocess.run([EXE, "-v"], check=True, capture_output=True).stdout
    if not out:
        out = subprocess.run([EXE, "-v"], check=True, capture_output=True).stderr
    version = out.decode().splitlines()[0]
    check(version == "tesseract 5.3.4", "wrong conventional OCR")
    return dict(version=version, program=sha(EXE), english=sha(ENG), bytes=ENG.stat().st_size)


def predict(im):
    result = subprocess.run(
        [EXE, "stdin", "stdout", "--psm", "3", "-l", "eng", "tsv"],
        input=encode(im),
        env={
            **os.environ,
            "OMP_THREAD_LIMIT": "1",
            "OMP_NUM_THREADS": "1",
            "TESSDATA_PREFIX": str(ENG.parent),
        },
        check=True,
        timeout=120,
        capture_output=True,
    )
    return result.stdout


@dataclass(frozen=True)
class Word:
    word: str
    box: tuple[int, int, int, int]


def lines(tsv, size):
    groups = defaultdict(list)
    for row in tsv.decode().splitlines()[1:]:
        fields = row.split("\t", 11)
        if fields[0] != "5":
            continue
        check(len(fields) == 12, "bad TSV")
        code = tuple(map(int, fields[1:5]))
        x, y, w, h = map(int, fields[6:10])
        check(0 <= x < x + w <= size[0] and 0 <= y < y + h <= size[1], "bad OCR rectangle")
        text = fields[-1].strip()
        if text:
            groups[code].append(Word(text, (x, y, x + w, y + h)))
    return list(groups.values())


def find(tsv_rows, query):
    """Return the first exact joined caption. Each field uses the union of its word boxes."""
    read = re.compile(r"^[^a-zA-Z]*" + re.escape(query) + r"[^a-zA-Z\[]*$", re.I | re.ASCII)
    mark = re.compile(r"^\[(?:[0-9]{2}|[A-Z]{2,3})\]")
    for row in tsv_rows:
        for i, v in enumerate(row):
            prefix, j, left = v.word.partition("[")
            if not read.fullmatch(prefix):
                continue
            if j:
                first = i
                line = j + left
            else:
                first = i + 1
                line = ""
            for end in range(first, min(len(row), first + 5)):
                if end != i:
                    line += row[end].word
                if mark.match(line):
                    return v.box, bounds(w.box for w in row[first : end + 1])
                if not line.startswith("[") or len(line) >= 5:
                    break
    return None, None
