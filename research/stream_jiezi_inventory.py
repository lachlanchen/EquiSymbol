"""Read only publisher metadata, not pixels or individual grades. Never export text or identifiers."""

from collections import Counter, defaultdict
from hashlib import sha256, sha1
from pathlib import Path
import json
import re
import subprocess
import sys
import time
import resource

from research.stream_legend import sha, write
from research.stream_cursive_sources import OUTPUT, LOCAL, MANIFEST, BOOK, read, load_rows
from research.stream_exam_kit import save_rows

TREE = Path(".local/stream-v1/materials/JieZi.git")
RELEASE = "af8833b93a46a87a0360e88caf5df45e7c2dc7fc"
SOURCE = Path(".local/stream-v1/materials/JieZi-Dataset.jsonl")
FOLDER = "JieZi-Dataset/"
LEDGER = LOCAL / "jiezi-images.jsonl.gz"
PUBLIC = OUTPUT / "external.json"


def git(*args):
    return subprocess.check_output(["git", "-C", str(TREE), *args])


def examine(raw):
    m = re.fullmatch(
        rb"version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize ([0-9]+)\n?", raw
    )
    if m:
        return m[1].decode(), int(m[2]), "lfs"
    if raw[:8] == b"\x89PNG\r\n\x1a\n" or raw[:3] == b"\xff\xd8\xff":
        return sha256(raw).hexdigest(), len(raw), "img"
    raise ValueError("Unknown pointer")


def table():
    entries = git("ls-tree", "-r", "-z", RELEASE + ":" + FOLDER.rstrip("/")).split(b"\0")[:-1]
    with subprocess.Popen(
        ["git", "-C", str(TREE), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        for row in entries:
            obj, name = row.decode().split("\t")
            if not name.startswith("images/"):
                continue
            mode, k, oid = obj.split()
            if k != "blob" or mode != "100644" or ".." in name or name.count("/") != 3:
                raise ValueError("Not a relative image file")
            proc.stdin.write(oid.encode() + b"\n")
            proc.stdin.flush()
            obj, kind, size = proc.stdout.readline().split()
            if kind != b"blob" or not 0 < int(size) < 10485760:
                raise ValueError("blob")
            b = proc.stdout.read(int(size))
            if (
                obj.decode() != oid
                or sha1(b"blob " + size + b"\0" + b).hexdigest() != oid
                or proc.stdout.read(1) != b"\n"
            ):
                raise ValueError("address")
            h, n, t = examine(b)
            yield name, dict(name=name, sha=h, length=n, storage=t)
        proc.stdin.close()
        if proc.wait():
            raise ValueError("Git exit")


def inspect(expected):
    if PUBLIC.exists() or LEDGER.exists():
        raise FileExistsError(PUBLIC)
    start = time.monotonic()
    if git("rev-parse", "HEAD").decode().strip() != RELEASE or sha(MANIFEST) != expected:
        raise ValueError("Pin the exact releases")
    card = git("show", RELEASE + ":README.md")
    if b"license: cc-by-nc-nd-4.0" not in card:
        raise ValueError("Expected research use only")
    pointer = git("show", RELEASE + ":" + FOLDER + SOURCE.name)
    digest, n, t = examine(pointer)
    if t != "lfs" or sha(SOURCE) != digest or SOURCE.stat().st_size != n:
        raise ValueError("jsonl")
    cs = set()
    raw = set()
    for r in load_rows(BOOK, read(MANIFEST)["ledger"]):
        if r["split"] == "Training" and r["decision"] == "eligible":
            raw.add(r["sha"])
            cs.add(r["label"])
    records = dict(table())
    tasks = Counter()
    scripts = Counter()
    heads = defaultdict(set)
    attached = defaultdict(set)
    pictures = defaultdict(set)
    label = defaultdict(set)
    script_dirs = defaultdict(set)
    bare = Counter()
    invalid = Counter()
    matches = 0
    for row in SOURCE.open("rb"):
        doc = json.loads(row)
        if set(doc) != set("question answer script character image task".split()) or not all(
            isinstance(v, str) for v in doc.values()
        ):
            raise ValueError("Unexpected fields")
        name = doc["image"]
        c = doc["character"]
        s = doc["script"]
        task = doc["task"]
        tasks[task] += 1
        scripts[s] += 1
        if not doc["answer"] or not doc["question"]:
            invalid["missing_text"] += 1
        if len(c) != 1:
            invalid["multiple_codepoints"] += 1
        if name not in records:
            invalid["missing_address"] += 1
            continue
        _, code, style, no = name.split("/")
        if len(c) == 2 and c.endswith("\u200c") and code == "U+" + format(ord(c[0]), "04X"):
            invalid["trailing_nonjoiner"] += 1
        if len(c) != 1 or code != "U+" + format(ord(c), "04X"):
            invalid["folder_mismatch"] += 1
        script_dirs[s].add(style)
        heads[s].add(c)
        pictures[s].add(name)
        attached[name].add(task)
        label[name].add((s, c))
        if task == "headword" and doc["answer"].strip() == c:
            bare["headword"] += 1
        if task == "script" and doc["answer"].strip() == s:
            bare["script"] += 1
        if records[name]["sha"] in raw:
            matches += 1
    by_image = defaultdict(set)
    for f, r in records.items():
        by_image[r["sha"]].update(label[f])
        r["tasks"] = sorted(attached[f])
        r["labels"] = sorted(label[f])
    stages = defaultdict(set)
    for s, rows in heads.items():
        for c in rows:
            stages[c].add(s)
    idx = save_rows(LEDGER, records.values())
    write(
        PUBLIC,
        dict(
            release=RELEASE,
            source=sha(__file__),
            license="CC BY-NC-ND 4.0",
            card=sha256(card).hexdigest(),
            data=digest,
            bytes=n,
            inventory=idx,
            rows=sum(tasks.values()),
            tasks=tasks,
            raw_short_answers=bare,
            unavailable=invalid,
            metadata_only=True,
            scripts={
                s: dict(
                    rows=v,
                    characters=len(heads[s]),
                    drawings=len(pictures[s]),
                    directories=sorted(script_dirs[s]),
                )
                for s, v in scripts.items()
            },
            characters=len(stages),
            stages=Counter(map(len, stages.values())),
            images=len(records),
            image_bytes=sum(a["length"] for a in records.values()),
            unique_content_ids=len(by_image),
            storage=Counter(r["storage"] for r in records.values()),
            tasks_per_image=Counter(map(len, attached.values())),
            character_script_conflicts=sum(len(k) > 1 for k in by_image.values()),
            character_conflicts=sum(len({v[1] for v in k}) > 1 for k in by_image.values()),
            multiple_labels_per_address=sum(len(v) > 1 for v in label.values()),
            nccu_fit=dict(
                pin=expected,
                rows_with_byte_match=matches,
                chars_shared=len(set(stages) & cs),
                images_with_byte_match=len(set(by_image) & raw),
            ),
            seconds=time.monotonic() - start,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print("sealed", sha(PUBLIC), len(records), len(stages), invalid)


if __name__ == "__main__":
    inspect(*sys.argv[1:])
