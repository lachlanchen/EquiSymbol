"""Recover the dated main-namespace articles from the original publisher XML."""

from datetime import date
from hashlib import sha1
import bz2
import re
import xml.etree.ElementTree as et
from . import study as s
from .study import c

DATE = re.compile(
    r"\{\{\s*date\s*\|\s*(2026)[年/-](\d{1,2})[月/-](\d{1,2})(?:日)?\s*[}|]", re.I
)


def read_dump():
    c.check(s.SUMS, s.RELEASE)
    c.check(s.XML, s.DUMP)
    assert (
        sha1(s.XML.read_bytes()).hexdigest() + "  " + s.XML.name
        in s.SUMS.read_text().splitlines()
    )
    with bz2.open(s.XML) as fd:
        for _, p in et.iterparse(fd):
            if not p.tag.endswith("}page"):
                continue
            if p.findtext("{*}ns") == "0" and p.find("{*}redirect") is None:
                rev = p.find("{*}revision")
                body = rev.findtext("{*}text") or ""
                m = DATE.search(body[:600])
                if m:
                    day = date(*map(int, m.groups()))
                    idx = int(p.findtext("{*}id"))
                    yield dict(
                        id=idx,
                        date=day.isoformat(),
                        title=p.findtext("{*}title"),
                        revision=int(rev.findtext("{*}id")),
                        updated=rev.findtext("{*}timestamp"),
                        content=c.digest(body.encode()),
                        body=body,
                        rank=c.digest(f"printed-news-2026|{idx}".encode()),
                    )
            p.clear()


def inspect():
    rows = sorted(read_dump(), key=lambda a: a["rank"])
    print(len(rows))
    keep = [
        x for x in rows if "報紙頭條" not in x["title"] and "报纸头条" not in x["title"]
    ]
    print(len(keep))
    for item in keep[:4]:
        print(item["id"], item["title"], repr(item["body"][:215]))
    print("cache", c.save(s.W / "wiki.json", rows))


if __name__ == "__main__":
    inspect()
