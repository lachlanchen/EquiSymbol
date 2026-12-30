"""The review itself, never the task label or a hand-selected passage, is the page."""

import os
from pathlib import Path

from research.visual_dialogue import common as c
from research.ink_span import study as energy

ROOT = Path("research/customer_questions")
PUBLIC = c.BASE / "customer-questions"
WORK = c.HOME / "customer-questions"
PLAN = "6adf6a6e01133056c6b0ff2df9bbd95aa1af7d857c9c766c4c40abfac911d365"
FILES = "3aab4157d0f2a7744facf2bcb4dcc126a8eedc8d4ef19dc84081da69d61c7e00"
JOINT = "c79c5855358d3c69623228cf379a000eb6658e659794b9c7b093f00b505e7ae4"
DOMAINS = dict(
    books=256,
    electronics=255,
    grocery=218,
    movies=261,
    restaurants=267,
    tripadvisor=230,
)
TOTAL = sum(DOMAINS.values())
VIEWS = ("print", "type", "other")
ARMS = ("joint", "warm", "full")
FIELDS = ("id", "title", "question", "context")
PICS = "pictures.zip"
SOURCE = "sources.jsonl.gz"


def path(key):
    return PUBLIC / (key + ".json")


def begin(stage, *files, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert __debug__ and not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= (16 if gpu else 10) << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        WORK.is_dir()
        and not WORK.is_symlink()
        and WORK.stat().st_uid == os.getuid()
        and not WORK.stat().st_mode & 0o077
    )
    bound = c.pins(
        [
            ROOT / "__init__.py",
            ROOT / "study.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            c.check(PUBLIC / "protocol.md", PLAN),
            c.check(PUBLIC / "files.json", FILES),
            *files,
        ]
    )
    return t, bound


def read(key, h):
    doc = c.read(path(key), h)
    assert doc["stage"] == key and doc["bindings"][str(PUBLIC / "protocol.md")] == PLAN
    c.verify(doc["bindings"])
    return doc


def finish(key, t, b, *, board=None, **items):
    if board is not None:
        items["board"] = energy.measure(board)
        assert items["board"]["allocated"] < 23 << 30
    c.verify(b)
    size = sum(f.stat().st_size for f in WORK.rglob("*") if f.is_file())
    assert size <= 6 << 30
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    body = dict(stage=key, bindings=b, cost=cost, storage=size, **items)
    h = c.save(path(key), body)
    read(key, h)
    print(key, h, flush=True)


def file(doc, k):
    return c.check(WORK / k, doc["files"][k])


def entries(doc, k):
    return c.consume(WORK / k, doc["files"][k])


def fetch(name):
    import urllib.request

    assert name in DOMAINS
    doc = c.read(PUBLIC / "files.json", FILES)
    f = WORK / (name + ".parquet")
    h = doc["sha256"][name]
    if not f.exists():
        url = doc["url"] + name + "/validation/0000.parquet"
        with urllib.request.urlopen(url, timeout=60) as stream:
            raw = stream.read((1 << 20) + 1)
        assert c.digest(raw) == h and len(raw) <= 1 << 20
        c.install(f, lambda b: b.write(raw))
    return c.check(f, h)


def raw_rows(name, columns=FIELDS):
    import pyarrow.parquet as pq

    p = pq.ParquetFile(fetch(name))
    data = p.read(columns=list(columns), use_threads=False)
    assert len(data) == DOMAINS[name] and data.column_names == list(columns)
    return data.to_pylist()


def address(field):
    # A source whitespace character occupies one space in both views.
    assert isinstance(field, str)
    return "".join(" " if v.isspace() else v for v in field)


def requests(rows):
    assert len(rows) == TOTAL
    for display in VIEWS:
        for i, x in enumerate(rows):
            j = x["donor"] if display == "other" else i
            y = rows[j]
            assert i == x["i"] and y["domain"] == x["domain"] and y["i"] == j
            if i != j:
                assert y["title"] != x["title"] and y["page"] != x["page"]
            txt = display == "type"
            yield dict(
                i=i,
                source=j,
                view=display,
                id=x["id"],
                domain=x["domain"],
                page=c.digest(y["page"]) if txt else y["page_png"],
                question=c.digest(x["query"]) if txt else x["query_png"],
            )


def blob(z, key):
    if key is None:
        return None
    b = z.read(key)
    assert c.digest(b) == key
    return b
