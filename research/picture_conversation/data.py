"""Seal pictured questions and a private address-only key before generation."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from equisymbol.visual_dialogue import ink
from radial.stream_folio import png
from research.vision_paths import raw_root
from research.visual_dialogue import common as c, corpus

E = c.BASE / "picture-conversation"
W = c.HOME / "picture-conversation"
R = Path("research/picture_conversation")
PUBLIC = E / "requests.json"
PRIVATE = W / "questions"
CODE = R / "data.py"
RULE = "07ebc510aa3ba29afc0b026f80d6bf48542e7d2b64ffb9f97175e0216eae733d"
DEV = "dfa367a9733ce53222918d0231d9b3bedc2b8ee831a2845f62dfc70701f2540a"
TRAIN = "b0fdb2bc1bd38dd3ca2ce5fa2ac3e02c6288ac914f241ac409a655ffb6619fa6"
FIT = "2ce318888d859f7f13a87c11b5bf0a06a368e3361e774f102b56986686ae1d37"
ASK = "Answer briefly from the passage. Give only the answer.\n"
DOMAINS = ("mctest", "gutenberg", "race", "cnn", "wikipedia")
RAW = raw_root() / "coqa"


def address(a):
    return c.digest("ink-conversation/1200358/" + a)


def observed(rows):
    # DEV is published as a single file. Discard all fields except the
    # source and the first four questions, before filtering or ranking.
    for j, r in enumerate(rows):
        questions = r["questions"][:4]
        assert [z["turn_id"] for z in questions] == [1, 2, 3, 4]
        yield (
            address(r["id"]),
            j,
            r["id"],
            r["source"],
            r["story"],
            [q["input_text"] for q in questions],
        )


def select():
    previous = corpus.training(FIT)
    bank = c.read(RAW / "train-official.json", TRAIN)["data"]
    ids = {r["id"] for r in bank}
    pages = {c.identity(r["story"]) for r in bank}
    other = {
        c.identity(s)
        for r in previous
        for s in (r.get("page"), r["question"], r["answer"])
        if s
    }
    source = sorted(observed(c.read(RAW / "dev-official.json", DEV)["data"]))
    assert len(source) == 500
    assert Counter(x[3] for x in source) == {k: 100 for k in DOMAINS}
    held = set()
    history = set()
    counts = {k: Counter() for k in DOMAINS}
    chosen = []
    for rank, j, key, group, text, questions in source:
        brief = counts[group]
        fingerprint = c.identity(text)
        why = None
        if key in ids or key in history:
            why = "repeated ID"
        elif fingerprint in pages:
            why = "train duplicate"
        elif fingerprint in other:
            why = "adapter duplicate"
        elif fingerprint in held:
            why = "page duplicate"
        elif not ink.supported(text) or not all(
            ink.supported(ASK + q, True) and q.strip() for q in questions
        ):
            why = "not printable"
        if why:
            brief[why] += 1
            continue
        held.add(fingerprint)
        history.add(key)
        if brief["selected"] >= 20:
            brief["other eligible"] += 1
            continue
        brief["selected"] += 1
        chosen.append((rank, j, key, group, text, questions))
    assert len(chosen) == 100
    return chosen, counts


def reserve(rule):
    clock = c.start()
    c.check(E / "protocol.md", rule)
    assert rule == RULE
    if PUBLIC.exists() or PRIVATE.exists():
        raise FileExistsError(PRIVATE)
    bindings = {
        **c.common(),
        str(E / "protocol.md"): rule,
        str(c.E / "training.json"): FIT,
        **c.pins([CODE, c.R / "corpus.py"]),
    }
    items, counts = select()
    W.mkdir(parents=True, exist_ok=True)
    records = []
    seen = set()
    source = []
    with TemporaryDirectory(dir=W) as tmp:
        directory = Path(tmp) / "pack"
        directory.mkdir()
        archive = directory / "inputs.zip"
        with ZipFile(archive, "w") as z:

            def image(im):
                k = ink.visual_hash(im)
                if k not in seen:
                    z.writestr(ZipInfo(k + ".png"), png(im))
                    seen.add(k)
                return k

            index = Counter()
            for i, (rank, j, story_id, domain, story, questions) in enumerate(items):
                page = image(ink.snapshot(story))
                turns = []
                for n, q in enumerate(questions, 1):
                    noise = 1 + int(c.digest(f"{story_id}/{n}")[:4], 16) % 31
                    picture = image(ink.snapshot(ASK + q, serif=True, damage=noise))
                    turns.append(
                        dict(
                            turn=n,
                            question=picture,
                            damage=noise,
                            text_sha256=c.digest(q),
                        )
                    )
                records.append(
                    dict(
                        id=rank,
                        ordinal=i,
                        domain=domain,
                        index=index[domain],
                        page=page,
                        text_sha256=c.digest(story),
                        characters=len(story),
                        questions=turns,
                    )
                )
                source.append(dict(id=rank, source_row=j, key=story_id))
                index[domain] += 1
                if (i + 1) % 10 == 0:
                    print("enrolled", i + 1, len(seen), flush=True)
        assert len({r["page"] for r in records}) == 100
        with ZipFile(archive) as z:
            for key in seen:
                assert ink.visual_hash(ink.photo(z.read(key + ".png"))) == key
        addr = c.rows(directory / "addresses.jsonl.gz", source)
        images = c.sha(archive)
        c.verify(bindings)
        directory.rename(PRIVATE)
    print(
        "ready",
        c.save(
            PUBLIC,
            dict(
                bindings=bindings,
                counts=counts,
                dev=DEV,
                train=TRAIN,
                cases=records,
                count=len(seen),
                pictures=images,
                addresses=addr,
                bytes=archive_size(),
                cost=c.cost(clock),
            ),
        ),
        flush=True,
    )


def archive_size():
    return (PRIVATE / "inputs.zip").stat().st_size


def panel(pin):
    info = c.read(PUBLIC, pin)
    c.verify(info["bindings"])
    c.check(E / "protocol.md", RULE)
    assert len(info["cases"]) == 100 and info["dev"] == DEV
    path = c.check(PRIVATE / "inputs.zip", info["pictures"])
    return info["cases"], path


if __name__ == "__main__":
    reserve(*sys.argv[1:])
