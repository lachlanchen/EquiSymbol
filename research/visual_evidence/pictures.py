"""Render each original passage once. No held solution is needed for printing."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

from PIL import Image
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from . import sources as data


OUT = data.PUBLIC / "views.json"
BASE = data.PRIVATE / "views"
VIEWS = ("clean", "jpeg")
NAMES = ("sources.gz", "pages.zip")


def rawsha(b):
    return sha256(b).hexdigest()


def eligibility(pin):
    if not __debug__ or sha(data.OUT) != pin:
        raise ValueError("Missing population digest")
    src = read(data.OUT)
    if src["bindings"] != data.files() or not any(src["qualified"].values()):
        raise ValueError("No matching source population")
    return src


def inputs(record):
    return load_rows(data.PRIVATE / "dev.sources.gz", record["private"]["dev.sources.gz"])


def capture(rows, fonts, archive):
    seen = {}
    census = Counter()
    files = []
    for row in rows:
        if set(row) != {"id", "group", "language", "question", "passage"}:
            raise ValueError("Use input fields only")
        lang = row["language"]
        p = row["passage"]
        key = (lang, p)
        novel = key not in seen
        if novel:
            im, layout = fonts[lang].print(p)
            assert len(layout) == len(p)
            page = dict(
                language=lang,
                passage=rawsha(p.encode()),
                pixels=rawsha(im.tobytes()),
                height=im.height,
                width=im.width,
                views={},
            )
            for view in VIEWS:
                raw = data.printing.encode(im, view)
                with Image.open(BytesIO(raw)) as check:
                    check.load()
                    assert check.size == im.size and check.mode == "L"
                    if view == "clean":
                        assert check.tobytes() == im.tobytes()
                h = rawsha(raw)
                page["views"][view] = h
                if not census[h]:
                    archive.writestr(h, raw)
                census[h] += 1
            seen[key] = page
        files.append(dict(id=row["id"], page=seen[key]))
    return files, dict(
        pages=len(seen),
        by_language=dict(Counter(k for k, _ in seen)),
        files=len(census),
        shared=sum(n - 1 for n in census.values()),
        rows=len(files),
    )


def verify(pin):
    if sha(OUT) != pin:
        raise ValueError("The two printings must be sealed")
    r = read(OUT)
    if any(sha(BASE / n) != r["files"][n] for n in NAMES) or r["code"] != sha(__file__):
        raise ValueError("Printed material changed")
    return r


def main(pin):
    t = perf_counter()
    root = cpu()
    r = eligibility(pin)
    if OUT.exists() or BASE.exists():
        raise ValueError("Keep prior images")
    with TemporaryDirectory(dir=data.PRIVATE) as tmp:
        path = Path(tmp) / "views"
        path.mkdir()
        fonts = {k: data.printing.Print(k) for k in data.LANG}
        with ZipFile(path / "pages.zip", "x") as z:
            manifest, census = capture(inputs(r), fonts, z)
        save_rows(path / "sources.gz", manifest)
        with ZipFile(path / "pages.zip") as z:
            assert len(z.namelist()) == census["files"] and all(
                rawsha(z.read(n)) == n for n in z.namelist()
            )
        hashes = {f: sha(path / f) for f in NAMES}
        assert list(load_rows(path / "sources.gz", hashes["sources.gz"])) == manifest
        for row, printed in zip(inputs(r), manifest, strict=True):
            assert (
                row["id"] == printed["id"]
                and rawsha(row["passage"].encode()) == printed["page"]["passage"]
            )
        assert eligibility(pin) == r
        cost = receipt(root, t)
        assert cost["seconds"] < 3600 and not cost["swap_bytes"]
        path.rename(BASE)
    write(OUT, dict(population=pin, files=hashes, code=sha(__file__), summary=census, cost=cost))
    print("terminal", census, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
