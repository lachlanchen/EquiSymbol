"""Archive the two directories, official styles and separate bilingual training records."""

from datetime import datetime, timezone
import re
import subprocess
import sys
from time import sleep
from urllib.parse import urldefrag, urljoin

from bs4 import BeautifulSoup

from . import study as s
from .study import c

SITE = "https://www.had.gov.hk/"
TRAIN = "https://www.lcsd.gov.hk/datagovhk/facility/facility-sc.json"
URLS = [
    (lang, 0, f"{SITE}{lang}/public_services/community_halls_centres.htm")
    for lang in s.LANG
]
CACHE = s.W / "publisher"
CODE = [s.R / "source.py"]
IMPORT = re.compile(r"""@import\s+(?:url\(\s*)?["']?([^'"\s\);]+)""", re.I)


def target(url):
    assert (
        (url == TRAIN or url.startswith(SITE)) and "\x00" not in url and len(url) < 512
    )
    return CACHE / c.digest(url)


def get(url, kind):
    data = target(url)
    record = data.with_suffix(".json")
    if record.exists():
        info = c.read(record)
        assert info["url"] == url and info["kind"] == kind
        return c.check(data, info["body"]).read_bytes(), info
    assert not data.exists()
    failures = sorted(CACHE.glob(data.name + "-*.failed"))
    attempts = [c.read(k) for k in failures]
    for n in range(len(failures), len(failures) + 3):
        sleep(0.4 + n)
        now = datetime.now(timezone.utc).isoformat()
        r = subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--compressed",
                "--silent",
                "--show-error",
                "--max-time",
                "22",
                "--max-filesize",
                "8000000",
                "-A",
                "Mozilla/5.0",
                "--write-out",
                "%{http_code}",
                url,
            ],
            capture_output=True,
        )
        status = r.stdout[-3:].decode("ascii", errors="replace")
        body = r.stdout[:-3]
        log = dict(at=now, status=status, exit=r.returncode)
        if r.returncode == 0 and status == "200" and body:
            info = dict(
                url=url,
                kind=kind,
                bytes=len(body),
                body=c.install(data, lambda f: f.write(body)),
                fetch=log,
                errors=attempts,
            )
            c.save(record, info)
            print(kind, url, len(body), flush=True)
            return body, info
        log.update(error=r.stderr.decode(errors="ignore")[:200], digest=c.digest(body))
        c.save(CACHE / (data.name + "-" + str(n) + ".failed"), log)
        attempts.append(log)
    raise ValueError((url, attempts[-1]))


def page(lang, region, url):
    html, record = get(url, "html")
    dom = BeautifulSoup(html, "html.parser", from_encoding="utf-8")
    assert dom.find("table") and "ISO-8859" not in (dom.original_encoding or "").upper()
    root = urljoin(url, dom.base.get("href", "")) if dom.base else url
    local = []
    other = []

    def add(where, href):
        full = urldefrag(urljoin(where, href)).url
        pool = local if full.startswith(SITE) else other
        if full not in pool:
            pool.append(full)

    for node in dom.select("link[href]"):
        if "stylesheet" in node.get("rel", []):
            add(root, node["href"])
    for node in dom.find_all("style"):
        for href in IMPORT.findall(node.get_text()):
            add(root, href)
    styles = []
    for css in local:
        assert len(local) < 40
        blob, desc = get(css, "css")
        assert b"<html" not in blob.lower()
        styles.append(desc)
        for href in IMPORT.findall(
            re.sub(r"/\*.*?\*/", "", blob.decode(errors="ignore"), flags=re.S)
        ):
            add(css, href)
    assert styles
    return dict(lang=lang, region=region, page=record, styles=styles, other=other)


def main(pin):
    assert pin == s.PLAN
    t, b, _ = s.begin("source", CODE)
    CACHE.mkdir(exist_ok=True, mode=0o700)
    pages = [page(*row) for row in URLS]
    files = {
        str(target(r["url"]).relative_to(s.W)): r["body"]
        for p in pages
        for r in (p["page"], *p["styles"])
    }
    raw, inventory = get(TRAIN, "json")
    assert len(pages) == 2 and b'"Name_en"' in raw and b'"Phone"' in raw
    files[str(target(TRAIN).relative_to(s.W))] = inventory["body"]
    s.finish("source", t, b, files, pages=pages, train=inventory)


if __name__ == "__main__":
    main(*sys.argv[1:])
