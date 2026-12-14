"""Serial, version-addressed acquisition of Commons ancient-script artwork."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha1, sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from time import monotonic, sleep
from urllib.parse import urlsplit
import unicodedata

import requests

PLAN = "63f5742c8b46bc66048412b8b6811fbeccb259cd5d07b72836bcebb6d5053d5b"
PUBLIC = Path("evidence/stream-v1/ancient/chronicle/")
CACHE = Path(".local/stream-v1/ancient/chronicle/commons")
ARCHIVE = Path("../ImagizedLanguageModel/artifacts/character_history_cross_source/commons")
UA = "EquiSymbol/1.0 (https://github.com/lachlanchen/EquiSymbol; visual language research)"
CAT = "Category:PD ancient script"
TYPES = ("oracle", "bronze", "seal")
APATH = "https://commons.wikimedia.org/w/api.php"
CAP = {3: 900, 2: 600, 1: 400}
FILENAME = re.compile(r"File:(.)-(oracle|bronze|seal)\.svg")
RADICALS = frozenset(unicodedata.normalize("NFKC", chr(k)) for k in range(0x2F00, 0x2FD6))
assert len(RADICALS) == 214


def sha(b):
    return sha256(b).hexdigest()


def unpack(f):
    return json.loads(f.read_bytes())


def save(path, data):
    raw = (
        json.dumps(
            data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("A preserved receipt changed " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def verified(stamp, b):
    return len(b) == stamp["bytes"] and sha1(b).hexdigest() == stamp["sha1"]


def original(stamp):
    for f in (CACHE / "raw" / (stamp["sha1"] + ".svg"), ARCHIVE / (stamp["sha1"] + ".svg")):
        if f.exists():
            data = f.read_bytes()
            if not verified(stamp, data):
                raise ValueError(f"Local SHA-1 does not match {f.name}")
            if stamp.get("sha256", sha(data)) != sha(data):
                raise ValueError("Different SVG")
            return data
    raise FileNotFoundError(stamp["sha1"])


class Credit(HTMLParser):
    def __init__(self):
        super().__init__()
        self.pieces = []

    def handle_data(self, name):
        self.pieces.append(name)

    def text(self, fragment):
        self.feed(fragment)
        self.close()
        return " ".join(" ".join(self.pieces).split())


def normalize(entry):
    page = entry["title"]
    name, stage = FILENAME.fullmatch(page).groups()
    out = dict(id=entry.get("pageid"), file=page, head=name, stage=stage)
    if not entry.get("imageinfo"):
        return dict(**out, reason="No image revision")
    item = entry["imageinfo"][0]
    meta = {key: v.get("value", "") for key, v in item["extmetadata"].items()}
    out.update(
        license=meta.get("LicenseShortName"),
        copyrighted=meta.get("Copyrighted"),
        creator=Credit().text(meta.get("Artist", "")),
        last_upload=item.get("user"),
        page=item.get("descriptionurl"),
        url=item.get("url"),
        timestamp=item.get("timestamp"),
        sha1=item.get("sha1"),
        bytes=item.get("size"),
    )
    if out["license"] not in {"Public domain", "CC0", "CC0 1.0"} or out["copyrighted"] not in {
        False,
        "False",
    }:
        return dict(**out, reason="No explicit public domain label")
    u = urlsplit(out["url"])
    p = urlsplit(out["page"])
    if (
        u.scheme != "https"
        or u.netloc != "upload.wikimedia.org"
        or not u.path.startswith("/wikipedia/commons/")
        or p.scheme != "https"
        or p.netloc != "commons.wikimedia.org"
    ):
        return dict(**out, reason="Nonstandard source")
    if not (
        re.fullmatch("[0-9a-f]{40}", out["sha1"])
        and item["mime"] == "image/svg+xml"
        and 0 < out["bytes"] <= 524288
    ):
        return dict(**out, reason="Unsupported revision")
    return out


def order(ch):
    return (ch not in RADICALS, sha(("illustrated-scroll-v1/" + ch).encode()))


def select(pages):
    by_char = defaultdict(dict)
    for p in pages:
        match = FILENAME.fullmatch(p["title"])
        if not match:
            continue
        head, stage = match.groups()
        if not unicodedata.name(head, "").startswith("CJK UNIFIED IDEOGRAPH-"):
            continue
        if stage in by_char[head]:
            raise ValueError("Duplicate title")
        by_char[head][stage] = p
    chosen = []
    counts = {}
    for total, limit in CAP.items():
        available = sorted((ch for ch, variants in by_char.items() if len(variants) == total), key=order)
        counts[str(total)] = len(available)
        for i, head in enumerate(available[:limit]):
            data = by_char[head]
            chosen.append(
                dict(
                    head=head,
                    index=i,
                    order=order(head),
                    stages=total,
                    names=[data[t]["title"] for t in TYPES if t in data],
                )
            )
    return dict(heads=chosen, available=counts)


class Source:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = UA
        self.start = monotonic()
        self.last = 0.0
        self.calls = 0

    def get(self, url, params=None):
        # One completed transfer at a time, at most one start each second.
        for n in range(5):
            if monotonic() - self.start > 10500:
                raise TimeoutError("Preserve cached replies and recheck resource use")
            sleep(max(0, self.last + 1.0 - monotonic()))
            self.last = monotonic()
            self.calls += 1
            try:
                r = self.session.get(url, params=params, timeout=30, allow_redirects=False)
                if r.status_code == 404 and params is None:
                    return None
                if r.status_code in (429, 500, 502, 503, 504):
                    wait = max(8 * (1 << n), int(r.headers.get("Retry-After", "0")))
                    print("Backoff", r.status_code, wait, flush=True)
                    sleep(wait)
                    continue
                r.raise_for_status()
                if r.status_code != 200:
                    raise ValueError("Unexpected route")
                if params is not None:
                    result = r.json()
                    if "warnings" in result:
                        raise ValueError(str(result["warnings"])[:500])
                    if result.get("error", {}).get("code") == "maxlag":
                        sleep(10 * (1 << n))
                        continue
                    if "query" not in result:
                        raise ValueError(str(result)[:240])
                return r.content
            except (requests.ConnectionError, requests.Timeout):
                sleep(6 * (1 << n))
        raise RuntimeError("Incomplete source; local replies remain")

    def api(self, **params):
        spec = dict(action="query", format="json", formatversion=2, maxlag=5, **params)
        path = CACHE / "metadata" / (sha(json.dumps(spec, sort_keys=True).encode()) + ".json")
        if not path.exists():
            raw = self.get(APATH, spec)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        return json.loads(path.read_bytes()), dict(file=path.name, sha256=sha(path.read_bytes()))

    def scan(self):
        args = {}
        allfiles = {}
        used = []
        while True:
            page, stamp = self.api(
                list="categorymembers",
                cmtitle=CAT,
                cmtype="file",
                cmlimit=500,
                cmprop="ids|title",
                **args,
            )
            used.append(stamp)
            for x in page["query"]["categorymembers"]:
                allfiles[x["title"]] = x
            if "continue" not in page:
                break
            args = page["continue"]
            assert len(used) < 90
        selection = select(allfiles.values())
        desc = dict(pages=used, files=len(allfiles), **selection)
        save(CACHE / "selection.json", desc)
        print("titles", len(allfiles), selection["available"], len(selection["heads"]), flush=True)
        return desc

    def metadata(self, selection):
        names = [n for v in selection["heads"] for n in v["names"]]
        index = {}
        used = []
        for i in range(0, len(names), 35):
            page, stamp = self.api(
                prop="imageinfo",
                titles="|".join(names[i : i + 35]),
                iiprop="url|sha1|timestamp|extmetadata|mime|size|user",
                iiextmetadatafilter="LicenseShortName|Artist|Credit|LicenseUrl|Copyrighted|UsageTerms",
            )
            used.append(stamp)
            for x in page["query"]["pages"]:
                if x["title"] not in names:
                    continue
                index[x["title"]] = normalize(x)
        assert len(set(names)) == len(names)
        files = [index.get(n, dict(file=n, reason="Unresolved title")) for n in names]
        print("metadata", len(files), Counter(f.get("reason", "ready") for f in files), flush=True)
        save(CACHE / "files.json", dict(pages=used, files=files))
        return files

    def drawings(self, files):
        cache = CACHE / "raw"
        cache.mkdir(parents=True, exist_ok=True)
        completed = []
        for i, stamp in enumerate(files):
            if "reason" in stamp:
                completed.append(stamp)
                continue
            try:
                data = original(stamp)
            except FileNotFoundError:
                data = self.get(stamp["url"])
                if data is None or not verified(stamp, data):
                    completed.append(dict(**stamp, reason="File absent or changed"))
                    continue
                dest = cache / (stamp["sha1"] + ".svg")
                with dest.open("xb") as f:
                    f.write(data)
            completed.append(dict(**stamp, sha256=sha(data)))
            if (i + 1) % 100 == 0:
                print(
                    "checked",
                    i + 1,
                    len(files),
                    self.calls,
                    round(monotonic() - self.start, 1),
                    flush=True,
                )
        print(
            "all", len(completed), Counter(f.get("reason", "downloaded") for f in completed), flush=True
        )
        save(CACHE / "verified.json", dict(files=completed))


def main(plan):
    if not __debug__ or sha((PUBLIC / "sources.md").read_bytes()) != plan or plan != PLAN:
        raise ValueError("Require the design receipt")
    src = Source()
    names = src.scan()
    stamps = src.metadata(names)
    src.drawings(stamps)
    print(
        "closed",
        sha((CACHE / "verified.json").read_bytes()),
        src.calls,
        round(monotonic() - src.start, 1),
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
