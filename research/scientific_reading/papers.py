"""Project paper, fields and questions. Only training rows get target addresses."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import tarfile
import unicodedata

from research.turn_memory import census as coqa
from . import study as s
from .study import c

TRAIN = "train"
DEV = "dev"
SPLITS = (TRAIN, DEV)
MEMBER = "qasper-{}-v0.3.json"


def path(split):
    assert split in SPLITS
    return split + ".jsonl.gz"


def original(split):
    """Use only the publisher's two original data members, never extract an archive on disk."""
    assert split in SPLITS
    member = MEMBER.format(split)
    with tarfile.open(c.check(s.ARCHIVE, s.SOURCE), "r:gz") as archive:
        members = archive.getmembers()
        assert len(members) == 3 and {m.name for m in members} == {
            member,
            "README.md",
            MEMBER.format(DEV if split == TRAIN else TRAIN),
        }
        obj = archive.getmember(member)
        assert obj.isfile() and obj.size < 200_000_000
        raw = archive.extractfile(obj).read()
        assert len(raw) == obj.size
    return c.digest(raw), json.loads(raw)


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())


def unpack(parts):
    result = []
    for text in parts:
        if not text or not text.strip():
            continue
        assert isinstance(text, str)
        result.append(text)
    return result


def fields(r):
    a = [r["title"], r["abstract"]]
    for group in r["full_text"]:
        a.append(group["section_name"])
        a.extend(group["paragraphs"])
    a.extend(x["caption"] for x in r["figures_and_tables"])
    return unpack(a)


def chunks(text):
    ink = coqa.ink(text)
    start = 0
    while len(ink) - start > 2048:
        n = ink.rfind(" ", start, start + 2048)
        stop = n + 1 if n >= start else start + 2048
        yield start, ink[start:stop]
        start = stop
    if start < len(ink):
        yield start, ink[start:]


def matches(texts, examples):
    out = set()
    for obs in examples:
        if not obs.startswith("FLOAT SELECTED"):
            out.update(texts.get(obs, ()))
    return sorted(out)


def project(key, raw, stats, split, visible, train_prompts):
    paper = fields(raw)
    locations = []
    names = defaultdict(list)
    for i, v in enumerate(paper):
        names[v].append(i)
        pieces = list(chunks(v))
        assert "".join(k for _, k in pieces) == coqa.ink(v)
        for a, body in pieces:
            assert 1 <= len(body) <= 2048
            locations.append([i, a, body])
        stats["fields"] += 1
        stats["more_than_one"] += int(len(pieces) > 1)
        stats["marks"] += len(v)
    stats["papers"] += 1
    stats["duplicates"] += len(paper) - len(names)
    stats["segments"] += len(locations)
    stats["max_segments"] = max(stats["max_segments"], len(locations))
    stats["max_fields"] = max(stats["max_fields"], len(paper))
    qs = []
    for i, v in enumerate(raw["qas"]):
        text = coqa.ink(v["question"])
        q = dict(at=i, key=c.digest(v["question_id"]), body=text)
        norm = clean(text)
        stats["questions"] += 1
        stats["outside"] += int(not 1 <= len(text) <= 256)
        stats["prior_question"] += int(norm in train_prompts)
        if split == TRAIN:
            sites = set()
            for r in v["answers"]:
                sites.update(matches(names, r["answer"]["evidence"]))
            q["sites"] = sorted(sites)
            stats["positive"] += int(bool(sites))
            stats["locations"] += len(sites)
            visible.add(norm)
        else:
            stats["repeat_questions"] += int(norm in visible)
        qs.append(q)
    assert paper and locations
    return dict(
        id=c.digest(key),
        title=c.digest(clean(raw["title"])),
        questions=qs,
        locations=locations,
        fields=len(paper),
    )


def screen(raw):
    return [
        set(raw),
        {clean(r["title"]) for r in raw.values()},
        {clean(r["abstract"]) for r in raw.values() if clean(r["abstract"])},
    ]


def enroll(now, files):
    papers = {}
    overlap = Counter()
    keys = [set(), set(), set()]
    coqas = c.read(coqa.TRAIN, coqa.d.TRAIN)
    earlier = {
        clean(q["input_text"]) for item in coqas["data"] for q in item["questions"]
    }
    passages = {clean(item["story"]) for item in coqas["data"]}
    identities = set()
    prompts = set()
    for split in SPLITS:
        report = Counter()
        turns = set()
        body = []
        for key, r in now[split].items():
            if split == TRAIN:
                dup = (
                    key in files[0],
                    clean(r["title"]) in files[1],
                    clean(r["abstract"]) in files[2],
                )
                for k, hit in zip(("id", "name", "abstract"), dup, strict=True):
                    overlap[k] += int(hit)
                if any(dup):
                    overlap["removed"] += 1
                    overlap["questions"] += len(r["qas"])
                    continue
            else:
                assert key not in keys[0] and clean(r["title"]) not in keys[1]
                assert not clean(r["abstract"]) or clean(r["abstract"]) not in keys[2]
                report["coqa_field"] += sum(clean(z) in passages for z in fields(r))
                report["train_field"] += sum(clean(z) in identities for z in fields(r))
            if split == TRAIN:
                keys[0].add(key)
                keys[1].add(clean(r["title"]))
                keys[2].add(clean(r["abstract"]))
                identities.update(clean(t) for t in fields(r) if clean(t))
            row = project(key, r, report, split, prompts, earlier)
            for q in row["questions"]:
                report["reused_identifier"] += int(q["key"] in turns)
                turns.add(q["key"])
            body.append(row)
        assert report["papers"] == len(body)
        papers[split] = (body, dict(report))
    return papers, dict(overlap)


def main():
    t, b = s.begin(
        "roster",
        s.R / "papers.py",
        c.check(s.ARCHIVE, s.SOURCE),
        "research/turn_memory/census.py",
        c.check(coqa.TRAIN, coqa.d.TRAIN),
    )
    source = {}
    signatures = {}
    for k in SPLITS:
        signatures[k], source[k] = original(k)
    originals = {k: len(z) for k, z in source.items()}
    assert (
        originals[TRAIN] == 888
        and sum(len(r["qas"]) for r in source[TRAIN].values()) == 2593
    )
    projected, overlap = enroll(source, screen(source[DEV]))
    counts, files = {}, {}
    for split, (articles, stats) in projected.items():
        raw = sha256()
        files[path(split)] = c.rows(s.W / path(split), articles)
        for stored, r in zip(
            c.consume(s.W / path(split), files[path(split)]), articles, strict=True
        ):
            assert stored == r
            raw.update(bytes.fromhex(r["id"]))
            for i, off, v in r["locations"]:
                raw.update(
                    i.to_bytes(4, "big")
                    + off.to_bytes(4, "big")
                    + bytes.fromhex(c.digest(v))
                )
            for q in r["questions"]:
                assert set(q) == (
                    {"key", "body", "at", "sites"}
                    if split == TRAIN
                    else {"key", "body", "at"}
                )
                raw.update(bytes.fromhex(q["key"]) + bytes.fromhex(c.digest(q["body"])))
        counts[split] = stats | dict(order=raw.hexdigest())
        print(split, stats, flush=True)
    s.finish(
        "roster",
        t,
        b,
        files=files,
        originals=originals,
        members=signatures,
        overlap=overlap,
        counts=counts,
        verified=True,
    )


if __name__ == "__main__":
    main()
