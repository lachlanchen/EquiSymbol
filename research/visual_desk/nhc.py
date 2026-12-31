"""Read the original NHC reports. No model inputs beyond the rendered whole page."""

from datetime import datetime, timezone
from pathlib import Path
from hashlib import sha256
import json
import os
import re
import requests
import pymupdf
from equisymbol.visible_pdf import pixels, render

BASE = "https://www.nhc.noaa.gov"
INDEX = BASE + "/data/tcr/index.php?basin=atl&season=2025"
ROOT = Path(".local/stream-v1/visual-desk/reports")
PUBLIC = Path("evidence/stream-v1/visual-desk")
PLAN = "8b211100db7ae5d6906cf1ed79a64844fd48024b00561443a14df98095990441"


def sha(value):
    return sha256(value if isinstance(value, bytes) else value.read_bytes()).hexdigest()


def dump(path, record):
    with path.open("xb") as f:
        f.write(
            (
                json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            ).encode()
        )
    return sha(path)


def checked(path, h):
    raw = path.read_bytes()
    if sha(raw) != h:
        raise ValueError(str(path))
    return raw


def get(url, local):
    path = ROOT / local
    note = path.with_suffix(".http.json")
    if note.exists():
        record = json.loads(note.read_bytes())
        assert record["url"] == url
        return checked(path, record["sha"]), record
    with requests.get(url, stream=True, timeout=(12, 64)) as r:
        r.raise_for_status()
        assert r.url == url
        data = bytearray()
        for chunk in r.iter_content(2**16):
            if len(data) + len(chunk) > 85 << 20:
                raise ValueError("Source exceeds the file limit")
            data.extend(chunk)
        raw = bytes(data)
        if local.endswith(".pdf") and not raw.startswith(b"%PDF-"):
            raise ValueError("Unexpected content")
        rec = dict(
            url=url,
            time=datetime.now(timezone.utc).isoformat(),
            bytes=len(raw),
            sha=sha(raw),
            last_modified=r.headers.get("Last-Modified"),
        )
    with path.open("xb") as f:
        f.write(raw)
    dump(note, rec)
    return raw, rec


def glyphs(page):
    for block in page.get_text(
        "rawdict",
        flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES,
        sort=True,
    )["blocks"]:
        for line in block.get("lines", []):
            cells = [
                (c["c"], [2 * x for x in c["bbox"]])
                for span in line["spans"]
                for c in span["chars"]
            ]
            if cells:
                yield from cells
                yield "\n", None


def layout(data):
    with pymupdf.open(stream=data, filetype="pdf") as f:
        assert len(f) >= 2 and f[1].rotation == 0
        picture = render(f, 1)
        text = " ".join(f[1].get_text("text", sort=True).split())
        chars = list(glyphs(f[1]))
        meta = dict(
            pages=len(f),
            page=2,
            dimensions=list(picture.size),
            characters=len(chars),
            letters=len(text),
        )
    return meta, pixels(picture), text, chars


def fetch():
    assert __debug__ and sha(PUBLIC / "reports.md") == PLAN
    os.umask(0o077)
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not (PUBLIC / "documents.json").exists()
    index, record = get(INDEX, "season.html")
    files = sorted(
        set(
            re.findall(
                r"/data/tcr/AL[01][0-9]2025_[A-Za-z]+\.pdf",
                index.decode("utf-8", "replace"),
            )
        )
    )
    assert [Path(k).name[:8] for k in files] == [f"AL{i:02d}2025" for i in range(1, 14)]
    enrolled = []
    for i, rel in enumerate(files, 1):
        dst = ROOT / str(i)
        try:
            data, note = get(BASE + rel, Path(rel).name)
            meta, raw, text, cells = layout(data)
            h = sha(raw)
            if dst.with_suffix(".png").exists():
                assert checked(dst.with_suffix(".png"), h) == raw
            else:
                dst.with_suffix(".png").write_bytes(raw)
            body = dict(text=text, cells=cells)
            rec = dst.with_suffix(".json")
            if rec.exists():
                assert json.loads(rec.read_bytes()) == json.loads(json.dumps(body))
            else:
                dump(rec, body)
            enrolled.append(dict(i=i, **note, **meta, image=h, material=sha(rec)))
            print(i, meta["letters"], h[:8], flush=True)
        except (requests.exceptions.RequestException, ValueError) as e:
            error = dict(
                i=i,
                url=BASE + rel,
                problem=str(e)[:256],
                time=datetime.now(timezone.utc).isoformat(),
            )
            with (ROOT / "attempts.jsonl").open("a") as f:
                f.write(json.dumps(error) + "\n")
            print("failed", error, flush=True)
    assert len(enrolled) == 13
    assert len(set(x["sha"] for x in enrolled)) == len(enrolled)
    print(
        dump(
            PUBLIC / "documents.json",
            dict(
                protocol=PLAN,
                program=sha(Path(__file__)),
                renderer=sha(Path("equisymbol/visible_pdf.py")),
                edition=pymupdf.VersionBind,
                index=record,
                documents=enrolled,
            ),
        )
    )


if __name__ == "__main__":
    fetch()
