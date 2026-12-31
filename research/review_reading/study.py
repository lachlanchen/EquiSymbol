"""The review itself, never the task label or a hand-selected passage, is the page."""

import os
from pathlib import Path

from research.visual_dialogue import common as c
from research.ink_span import study as energy


from research.customer_questions import study as previous
from hashlib import sha1
import unicodedata

ROOT = Path("research/review_reading")
PUBLIC = c.BASE / "review-reading"
WORK = c.HOME / "review-reading"
PLAN = "e4b2955c8b3e6d16041b194ba102a63dcc89df6675f56183656fbea477f6f338"
FILES = "530b83a7304ae6a2d62631fa9625886534c83eb947f4c89814af7636da813ebc"
DEVELOPMENT = "921c8b57bbb66806133992e8b98c1f338cad50e8d73e51ad32231f87fd3360af"
COMPARATOR = "31f8ea79f0878f419f9548a796fade89ab309188b057ccd599671ab9148a8c1c"
E = Path("equisymbol")
DOMAINS = tuple(previous.DOMAINS)
VIEWS = previous.VIEWS
ARMS = ("joint", "review")
FIELDS = previous.FIELDS
PICS = "pictures.zip"
SOURCE = "sources.jsonl.gz"
MODELS = "review.safetensors"
SEED = 30270174


def path(key):
    return PUBLIC / (key + ".json")


def begin(stage, *files, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert __debug__ and not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 20 << 30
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
            c.check(PUBLIC / "inventory.json", FILES),
            *files,
        ]
    )
    if gpu:
        import torch

        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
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
    assert size <= 5 << 30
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


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def archive(domain, split):
    import urllib.request

    assert domain in DOMAINS and split in ("train", "test")
    release = c.read(PUBLIC / "inventory.json", FILES)
    pos = release[split][DOMAINS.index(domain)]
    assert pos["path"] == domain + "/" + split + "/0000.parquet"
    name = WORK / (split + "-" + domain + ".parquet")
    if name.exists():
        raw = name.read_bytes()
    else:
        with urllib.request.urlopen(release["url"] + pos["path"], timeout=45) as stream:
            raw = stream.read(pos["size"] + 1)
    assert len(raw) == pos["size"]
    if "lfs" in pos:
        assert c.digest(raw) == pos["lfs"]["oid"]
    else:
        assert (
            sha1(("blob " + str(len(raw))).encode() + bytes([0]) + raw).hexdigest()
            == pos["oid"]
        )
    if not name.exists():
        c.install(name, lambda w: w.write(raw))
    return c.check(name, c.digest(raw))


def raw(domain, split, *, labels=False):
    import pyarrow.parquet as pq

    data = pq.ParquetFile(archive(domain, split))
    fields = (*FIELDS, "answers") if labels else FIELDS
    records = data.read(columns=list(fields), use_threads=False)
    assert len(records) > 0 and records.column_names == list(fields)
    return records.to_pylist()


def cal(domain, title):
    key = domain + "\n" + norm(title)
    return int(c.digest(key)[:16], 16) % 7 == 0


def answers(row):
    d = row["answers"] or {}
    refs = d.get("text") or []
    assert all(isinstance(v, str) for v in refs)
    return [x for x in refs if x.strip()]


def sites(row):
    """All distinct literal addresses, including long answers for the diagnostics."""
    d = row["answers"] or {}
    refs = d.get("text") or []
    starts = d.get("answer_start") or []
    assert len(refs) == len(starts)
    page = previous.address(row["context"])
    positions = set()
    for answer, start in zip(refs, starts, strict=True):
        if not answer.strip():
            continue
        value = previous.address(answer)
        if (
            isinstance(start, int)
            and start >= 0
            and page[start : start + len(value)] == value
        ):
            positions.add((start, start + len(value)))
        else:
            at = page.find(value)
            while at >= 0:
                positions.add((at, at + len(value)))
                at = page.find(value, at + 1)
    return sorted(positions)


def blob(z, key):
    if key is None:
        return None
    b = z.read(key)
    assert c.digest(b) == key
    return b
