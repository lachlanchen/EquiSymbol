"""Acquire the full second pages of NHC reports for the two 2024 seasons."""

from datetime import datetime, timezone
from pathlib import Path
import json
import os
import re
import pymupdf
import requests
from research.visual_desk.nhc import sha, checked, dump, layout, BASE

PUBLIC = Path("evidence/stream-v1/article-views")
WORK = Path(".local/stream-v1/article-views")
ROOT = WORK / "reports"
PLAN = "36c1ea99a750d6e8db7b2a66c0e76f8040384f52e8e5f925efa36bfab445abc9"
INDEX = {
    "AL": (BASE + "/data/tcr/?basin=atl&season=2024", 19),
    "EP": (BASE + "/data/tcr/index.php?basin=epac&season=2024", 14),
}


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


def put_picture(name, data, record, code):
    dst = ROOT / name
    description, png, text, cells = layout(data)
    h = sha(png)
    where = dst.with_suffix(".png")
    if where.exists():
        assert checked(where, h) == png
    else:
        where.write_bytes(png)
    body = dict(text=text, cells=cells)
    rec = dst.with_suffix(".json")
    if rec.exists():
        assert json.loads(rec.read_bytes()) == json.loads(json.dumps(body))
    else:
        dump(rec, body)
    return dict(
        id=name, basin=code, **record, **description, image=h, material=sha(rec)
    )


def main():
    assert __debug__ and sha(PUBLIC / "protocol.md") == PLAN
    os.umask(0o077)
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not (PUBLIC / "documents.json").exists()
    receipt, files, errors = {}, [], []
    for code, (url, size) in INDEX.items():
        html, receipt[code] = get(url, code + ".html")
        links = sorted(
            set(
                re.findall(
                    r"/data/tcr/" + code + r"[0-9]{2}2024_[A-Za-z-]+\.pdf",
                    html.decode("utf-8", "replace"),
                )
            )
        )
        assert [Path(k).name[:8] for k in links] == [
            f"{code}{i:02d}2024" for i in range(1, size + 1)
        ]
        for path in links:
            stem = Path(path).name
            name = stem[:4]
            try:
                data, info = get(BASE + path, stem)
                item = put_picture(name, data, info, code)
                files.append(item)
                print(name, item["letters"], item["material"][:8], flush=True)
            except (requests.exceptions.RequestException, ValueError) as error:
                attempt = dict(
                    id=name,
                    url=BASE + path,
                    error=type(error).__name__,
                    time=datetime.now(timezone.utc).isoformat(),
                )
                with (ROOT / "failed.jsonl").open("a") as f:
                    f.write(json.dumps(attempt) + "\n")
                print("Unavailable", name, str(error)[:90], flush=True)
                errors.append(attempt)
    assert not errors, errors
    assert (
        len({x["sha"] for x in files})
        == len(files)
        == sum(n for url, n in INDEX.values())
    )
    assert len({x["image"] for x in files}) == len(files)
    assert sum(v.stat().st_size for v in ROOT.rglob("*") if v.is_file()) < 2 << 30
    attempts = ROOT / "failed.jsonl"
    print(
        dump(
            PUBLIC / "documents.json",
            dict(
                plan=PLAN,
                index=receipt,
                documents=files,
                edition=pymupdf.VersionBind,
                retried=[json.loads(t) for t in attempts.read_text().splitlines()]
                if attempts.exists()
                else [],
                sources={
                    str(p): sha(p)
                    for p in [
                        Path(__file__),
                        Path("research/visual_desk/nhc.py"),
                        Path("equisymbol/visible_pdf.py"),
                    ]
                },
            ),
        )
    )


if __name__ == "__main__":
    main()
