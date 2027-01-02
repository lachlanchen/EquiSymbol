"""Preserve both graphical map buttons in the table cells."""

from bs4 import BeautifulSoup
from urllib.parse import urljoin
import sys
from . import source, study as s


def main(pin):
    t, b, parent = s.begin(
        "symbols", [s.R / "source.py", s.R / "symbols.py"], "source", pin
    )
    sizes = {}
    for page in parent["pages"]:
        url = page["page"]["url"]
        soup = BeautifulSoup(
            source.target(url).read_bytes(), "lxml", from_encoding="utf-8"
        )
        for img in soup.select("table img[src]"):
            address = urljoin(url, img["src"])
            sizes[address] = sizes.get(address, 0) + 1
    files = {}
    icons = []
    assert sorted(sizes.values()) == [234, 234]
    for url in sorted(sizes):
        body, meta = source.get(url, "svg")
        assert (
            b"<svg" in body and b"<script" not in body.lower() and url.endswith(".svg")
        )
        files[str(source.target(url).relative_to(s.W))] = meta["body"]
        icons.append(meta)
    s.finish("symbols", t, b, files, icons=icons, occurrences=sizes, source=pin)


if __name__ == "__main__":
    main(*sys.argv[1:])
