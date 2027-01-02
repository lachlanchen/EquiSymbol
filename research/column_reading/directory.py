"""Cache the two official editions of the directory, without predictions."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from time import sleep, time
from urllib.parse import urljoin, urlsplit
from bs4 import BeautifulSoup

SITE = "https://www.hkpl.gov.hk"
INDEX = "/en/locations/libraries.html"
W = Path(".local/stream-v1/column-reading")
PAGES = W / "publisher"
LANGS = ("en", "tc")
LABELS = {
    "en": ["Address", "Telephone", "Fax", "Email"],
    "tc": ["地址", "電話", "傳真", "電子郵件"],
}
EXCLUDED = {
    "/en/locations/kowloon-city/library/" + x + ".html" for x in ("hung-hom", "kowloon")
}


def digest(blob):
    return sha256(blob).hexdigest()


def rank(path):
    return digest(("two-columns-v1/" + path).encode())


def record(file, obj):
    data = (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    put(file, data)
    return digest(data)


def put(file, blob):
    if file.exists():
        if file.read_bytes() != blob:
            raise ValueError(file)
    else:
        file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with file.open("xb") as f:
            f.write(blob)


def location(path):
    if not re.fullmatch(r"/[a-zA-Z0-9/_-]+\.(?:html|css)", path) or "//" in path:
        raise ValueError("Unexpected directory path")
    return PAGES / path[1:]


def retrieve(path):
    target = location(path)
    note = target.with_suffix(target.suffix + ".json")
    if not note.exists():
        if target.exists():
            raise ValueError("Missing address metadata")
        for attempt in range(2):
            sleep(0.38 + attempt)
            ts = time()
            response = subprocess.run(
                [
                    "curl",
                    "--compressed",
                    "--silent",
                    "--show-error",
                    "--fail",
                    "--max-time",
                    "16",
                    "--max-filesize",
                    "3000000",
                    "-A",
                    "Mozilla/5.0",
                    "--write-out",
                    "%{http_code}",
                    SITE + path,
                ],
                capture_output=True,
            )
            code = response.stdout[-3:]
            body = response.stdout[:-3]
            if response.returncode == 0 and code == b"200" and body:
                put(target, body)
                record(note, dict(url=SITE + path, retrieved=ts, sha=digest(body)))
                break
        else:
            raise ValueError("HTTP " + str(code))
    out = target.read_bytes()
    d = json.loads(note.read_bytes())
    assert d["url"] == SITE + path and d["sha"] == digest(out)
    return out, d


def html(blob):
    return BeautifulSoup(blob.decode("utf-8-sig"), "html.parser")


def links(doc, base, expr):
    keys = {}
    for a in doc.select("a[href]"):
        url = urlsplit(urljoin(SITE + base, a["href"]))
        if url.netloc == "www.hkpl.gov.hk" and re.fullmatch(expr, url.path):
            keys[url.path] = 1
    return list(keys)


def values(doc, lang):
    area = doc.select_one("#info_tab_1 .contact")
    if area is None:
        raise ValueError("no area")
    values = {}
    for h in area.select("h3"):
        label = "".join(h.stripped_strings).strip(":： ")
        if label not in LABELS[lang]:
            continue
        p = h.find_next_sibling()
        if p is None or p.name != "p" or label in values:
            raise ValueError("no field")
        values[label] = " ".join(p.stripped_strings).strip()
    if len(values) != 4 or not all(values.values()):
        raise ValueError("incomplete")
    address, phone, fax, email = [values[k] for k in LABELS[lang]]
    if any(not re.fullmatch(r"\d{4}\s*\d{4}", v, re.ASCII) for v in (phone, fax)):
        raise ValueError("phone count")
    if not re.fullmatch(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", email):
        raise ValueError("email count")
    ids = [re.sub(r"\s", "", v).lower() for v in (phone, fax, email)]
    if ids[0] == ids[1]:
        raise ValueError("shared phone and fax")
    return ids, [address, phone, fax, email]


def styles(doc):
    return [
        link["href"]
        for link in doc.select('link[rel="stylesheet"][href]')
        if link.get("media") is None
    ]


def original(path):
    h, d = retrieve(path)
    doc = html(h)
    css = styles(doc)
    assert "/common/mainsite/css/style.css" in css
    assets = [retrieve(name)[1] for name in css]
    return doc, dict(**d, styles=assets)


def get_pair(link):
    records = {}
    expected = None
    for lang in LANGS:
        path = "/" + lang + link[3:]
        blob, d = retrieve(path)
        ids, _ = values(html(blob), lang)
        if expected is None:
            expected = ids
        elif ids != expected:
            raise ValueError("nonparallel")
        _, records[lang] = original(path)
    return expected, records


def main():
    os.umask(0o077)
    assert not (W / "order.json").exists()
    source, first = retrieve(INDEX)
    districts = links(html(source), INDEX, r"/en/locations/[a-z-]+/libraries\.html")
    assert len(districts) == 18
    visits = []
    seen = set()
    for base in districts:
        rec = dict(path=base, tried=[])
        visits.append(rec)
        try:
            blob, rec["record"] = retrieve(base)
        except ValueError as exc:
            rec["error"] = str(exc)
            continue
        branches = links(
            html(blob),
            base,
            re.escape(base.rsplit("/", 1)[0]) + r"/library/[a-z0-9_-]+\.html",
        )
        rec["links"] = sorted(branches, key=rank)
        for link in rec["links"]:
            entry = dict(link=link, rank=rank(link))
            rec["tried"].append(entry)
            if link in EXCLUDED:
                entry.update(reason="inspected")
                continue
            try:
                ids, d = get_pair(link)
                if seen.intersection(ids):
                    raise ValueError("repeated")
            except (AssertionError, ValueError) as exc:
                entry.update(reason=str(exc) or "source")
                continue
            rec.update(library=link, editions=d)
            seen.update(ids)
            break
        print(
            base.split("/")[-2],
            len(branches),
            len(rec["tried"]),
            "library" in rec,
            flush=True,
        )
    print(
        "paired",
        sum("library" in r for r in visits),
        record(W / "order.json", dict(first=first, districts=visits)),
        flush=True,
    )


if __name__ == "__main__":
    main()
