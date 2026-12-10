"""Freeze external cohorts independently of trained predictors."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from urllib.request import urlopen

import pyarrow.parquet as pq

from research.sweep import write

DATA = Path(".local/parity")
EVIDENCE = Path("evidence/parity")
SOURCES = {
    "django.tar.gz": ("https://files.pythonhosted.org/packages/d3/e8/536555596dbb79f6e77418aeb40bdc1758c26725aba31919ba449e6d5e6a/Django-5.1.4.tar.gz",
                      "de450c09e91879fa5a307f696e57c851955c910a438a35e6b4c895e86bedc82a"),
    "wiki103.parquet": ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/train-00000-of-00002.parquet",
                        "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"),
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def ensure_inputs():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in SOURCES.items():
        path = DATA/name
        if not path.exists():
            tmp = path.with_suffix(".partial")
            with urlopen(url+"?download=true", timeout=120) as response, tmp.open("wb") as dest:
                while block := response.read(1024*1024):
                    dest.write(block)
            if digest(tmp.read_bytes()) != expected:
                raise ValueError("Unexpected downloaded input: "+name)
            tmp.replace(path)
        if digest(path.read_bytes()) != expected:
            raise ValueError("Unexpected input: "+name)


def django():
    with tarfile.open(DATA/"django.tar.gz") as archive:
        for entry in archive:
            p = PurePosixPath(entry.name)
            if not entry.isfile() or len(p.parts)<3 or p.parts[1]!="django" or p.suffix!=".py":
                continue
            if {"migrations", "tests", "test"} & set(p.parts):
                continue
            try:
                yield str(p), archive.extractfile(entry).read().decode("utf-8")
            except UnicodeDecodeError:
                continue


def wiki():
    # Shard edges can fall in the middle of an article. Emit only bounded pairs of titles.
    lines = pq.ParquetFile(DATA/"wiki103.parquet").iter_batches(batch_size=32768,columns=["text"])
    def records():
        for batch in lines:
            yield from batch.column(0).to_pylist()
    stream=iter(records())
    prev, current = "", next(stream)
    title, body = None, []
    for following in stream:
        if re.fullmatch(r" = [^=].*? = \n",current) and not prev.strip() and not following.strip():
            if title is not None:
                yield title,"".join(body)
            title, body=current.strip(),[]
        if title is not None:
            body.append(current)
        prev,current=current,following


def key(title):
    return " ".join(title.strip(" =").casefold().split())


def freeze():
    ensure_inputs()
    counts, panels = {}, {}
    for domain, rows in (("python",django()),("wiki",wiki())):
        old=json.loads(Path(f"evidence/sweep/{domain}-corpus.json").read_text())["splits"]
        earlier=[r for split in old.values() for r in split]
        names={key(r[0]) for r in earlier}
        # Old article records can include initial whitespace. Titles are also checked explicitly.
        seen={r[1] for r in earlier}
        groups=set()
        candidates=[]
        for name,text in rows:
            raw=text.encode()
            full=digest(raw)
            if len(raw)<256 or full in seen or key(name) in names or key(name) in groups:
                continue
            prefix=raw[:16384].decode("utf8",errors="ignore").encode()
            pid=digest(prefix)
            if pid in seen:
                continue
            groups.add(key(name))
            seen.update((pid,full))
            rank=digest(("radial-parity-v1/"+domain+"/"+name).encode())
            candidates.append((rank,name,full,pid,len(prefix),prefix))
        candidates.sort()
        counts[domain]=len(candidates)
        panels[domain]=[]
        for i,(rank,name,full,pid,size,prefix) in enumerate(candidates[:384]):
            path=DATA/"texts"/pid
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(prefix)
            panels[domain].append(dict(cohort=i//128+1,rank=rank,name=name,sha256=full,prefix_sha256=pid,bytes=size))
        if len(panels[domain])!=384:
            raise ValueError((domain,len(panels[domain])))
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    write(EVIDENCE/"reservation.json",dict(sources=SOURCES,eligible=counts,panels=panels))
    print(counts,flush=True)


if __name__=="__main__":
    freeze()
