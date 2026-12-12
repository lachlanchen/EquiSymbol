"""Read the pinned BIRD texts and original artwork without running publisher code."""

from __future__ import annotations
from collections import Counter
import hashlib
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
import time
import regex
from PIL import Image
from radial.stream_actions import Alphabet
from radial.stream_folio import Folio, Glyph
from radial.stream_exchange import dumps, loads
from radial.stream_tape import Joint
from research.stream_legend import sha, write, read
from research.stream_mixed_material import language
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

PUBLIC = Path("evidence/stream-v1/bronze/")
LOCAL = Path(".local/stream-v1/bronze/")
ROOT = Path(".local/stream-v1/materials/BIRD")
COMMIT = "785916d6097448b0944c63628dce5b3aae30a107"
PLAN = "1be12c352278f15b805c809a8c112975f6aa6c66901c86e10ff014af55c1a931"
FILES = dict(train="data/tapt_train.txt", test="data/tapt_test.txt", background="data/dapt.txt")
PICTURE = re.compile(r"\[UNK-[0-9]{5}-[0-9]+\]")
HAN = regex.compile(r"\p{Unified_Ideograph}")
MISSING = "\ufffc"
SOURCE = PUBLIC / "sources.json"


def digest(x):
    return hashlib.sha256(x).hexdigest()


def safe():
    cg = cpu()
    if int((cg / "memory.max").read_text()) > 4 * 1024**3:
        raise RuntimeError("Use one CPU and up to four GiB")
    return cg


def materials():
    if sha(PUBLIC / "plan.md") != PLAN:
        raise ValueError("Unrecognized study")
    entries = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-tree", "-r", "-z", COMMIT, "--", "UNK", *FILES.values(), "LICENSE"]
    )
    versions = {}
    for item in entries.split(b"\0"):
        if not item:
            continue
        lhs, path = item.split(b"\t")
        mode, kind, oid = lhs.split()
        name = path.decode()
        if name not in (*FILES.values(), "LICENSE") and not (
            name.startswith("UNK/") and name.endswith(".png") and PICTURE.fullmatch(name[4:-4])
        ):
            raise ValueError("Unexpected source file")
        data = (ROOT / name).read_bytes()
        if (
            mode != b"100644"
            or kind != b"blob"
            or hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode() != oid
        ):
            raise ValueError("Edited publisher copy")
        versions[name] = digest(data)
    if len(versions) != 32:
        raise ValueError("Incomplete archive")
    return versions


def authenticate(pin):
    if not pin or sha(SOURCE) != pin:
        raise ValueError("Need source reservation digest")
    cfg = read(SOURCE)
    if (
        cfg["code"] != sha(__file__)
        or cfg["study"] != PLAN
        or cfg["files"] != materials()
        or cfg["publisher"] != COMMIT
    ):
        raise ValueError("Different source")
    return cfg


def lines(part):
    rows = (ROOT / FILES[part]).read_text(encoding="utf-8").splitlines()
    if any((not line and part != "background") or MISSING in line for line in rows):
        raise ValueError("source address ambiguity")
    return rows


def projection(line):
    # The physical marks, including missing ones, occupy one position each.
    # Never pass the collection's bracketed names into a context scorer.
    s = PICTURE.sub(MISSING, line)
    if "UNK" in s:
        raise ValueError("unknown bracket convention")
    return s


def art():
    result = {}
    for path in sorted((ROOT / "UNK").glob("*.png")):
        with Image.open(BytesIO(path.read_bytes())) as im:
            if im.mode != "RGBA":
                raise ValueError("unexpected artwork")
            result[path.stem] = Glyph.from_image(im)
    return result


def imported(spelling, images, line):
    s = projection(line)
    cells = list(spelling.render(s.encode()).cells)
    found = []
    absent = []
    sites = iter(i for i, ch in enumerate(s) if ch == MISSING)
    for m in PICTURE.finditer(line):
        j = next(sites)
        name = m[0]
        obj = images.get(name)
        if obj is None:
            absent.append((j, name))
        else:
            cells[j] = obj
            found.append((j, name, obj.digest))
    assert next(sites, None) is None
    return Folio(tuple(cells)), s, found, absent


def channels(source, joints):
    source = source.strip_labels()
    pages = list(source.pages(24))
    naked = Folio.join(pages)
    if naked.fingerprint != source.fingerprint:
        raise ValueError("page mismatch")
    reports = {}
    for mode, joint in joints.items():
        code = joint.encode(naked)
        payload = dumps(code)
        back = joint.read(loads(payload, joint))
        if source != back.cells.strip_labels():
            raise ValueError("glyph drift")
        reports[mode] = dict(
            words=len(back.addresses),
            objects=len(back.objects),
            payload=digest(payload),
            size=len(payload),
            bank=len(code.bank),
        )
        naked = back.cells.strip_labels()  # actual pixel relay
    return naked, reports, [digest(p) for p in pages]


def case(spelling, images, part, index, line, joints):
    source, s, found, absent = imported(spelling, images, line)
    naked, both, pages = channels(source, joints)
    for joint in joints.values():
        proposed = "".join(joint.known(g) or MISSING for g in naked.cells)
        if proposed.encode() != s.encode():
            raise ValueError("Text changed")
    if not all(x["objects"] == len(found) for x in both.values()):
        raise ValueError("Nonliteral shape lost")
    change = None
    if found:
        i, _, key = found[0]
        other = next(c for c in images.values() if c.digest != key)
        changed = Folio((*naked.cells[:i], other, *naked.cells[i + 1 :]))
        result, travel, _ = channels(changed, joints)
        if [j for j, (a, b) in enumerate(zip(naked.cells, result.cells, strict=True)) if a != b] != [i]:
            raise ValueError("Intervention did not replace exactly one site")
        change = dict(
            slot=i, actual=key, replacement=other.digest, after=result.fingerprint, both=travel
        )
    return dict(
        part=part,
        index=index,
        line=digest(line.encode()),
        visible=len(naked),
        sha=naked.fingerprint,
        pages=pages,
        found=found,
        absent=absent,
        check=both,
        changed=change,
    )


def split_info():
    fit = lines("train")
    background = lines("background")
    test = lines("test")
    source = set(fit) | set(background)

    def ordinary(row):
        return "".join(c for c in projection(row) if HAN.fullmatch(c))

    training = {ordinary(row) for row in source}
    keys = [x for x in dict.fromkeys(test) if x not in source]
    return dict(
        lengths={
            k: len(rows) for k, rows in (("train", fit), ("background", background), ("test", test))
        },
        held_exact_shared=sum(x in source for x in test),
        unique_primary=len(keys),
        han_only_shared=sum(ordinary(x) in training for x in keys),
    )


def run(pin):
    start = time.perf_counter()
    cg = safe()
    if pin != PLAN or SOURCE.exists():
        raise ValueError("Expected new source pass")
    files = materials()
    images = art()
    _, native = language()
    spelling = native.alphabet.spelling
    joints = dict(native=native, qwen=Joint(Alphabet.qwen(spelling)))
    totals = {}
    rows = []
    addresses = []
    for part in ("train", "test"):
        observed = []
        missing = []
        for i, line in enumerate(lines(part)):
            row = case(spelling, images, part, i, line, joints)
            rows.append(row)
            observed.extend(t[1] for t in row["found"])
            missing.extend(t[1] for t in row["absent"])
            if row["found"] or row["absent"]:
                addresses.append(
                    {k: row[k] for k in ("part", "index", "line", "found", "absent", "sha")}
                )
        totals[part] = dict(
            with_art=len(observed),
            identifiers=len(set(observed)),
            repeated=sum(v > 1 for v in Counter(observed).values()),
            unavailable=len(missing),
            absent_names=len(set(missing)),
        )
        print(part, totals[part], round(time.perf_counter() - start, 2))
    unused = set(images) - {a[1] for row in rows for a in row["found"]}
    sheet = Folio(tuple(images.values()))
    _, artwork, frames = channels(sheet, joints)
    counts = split_info()
    counts["empty_background"] = lines("background").count("")
    ledger = save_rows(LOCAL / "materials.jsonl.gz", rows)
    if ledger != "c7f78c2cfe96a8c17573189c250f20445b623d72427509df1ddb69a9c1ce08e6":
        raise ValueError("physical ledger changed")
    write(
        SOURCE,
        dict(
            publisher=COMMIT,
            study=PLAN,
            code=sha(__file__),
            files=files,
            script_inputs={
                f: sha(f)
                for f in (
                    "radial/stream_folio.py",
                    "radial/stream_tape.py",
                    "radial/stream_actions.py",
                    "radial/stream_exchange.py",
                    "radial/stream_factor_code.py",
                    "research/stream_mixed_material.py",
                )
            },
            counts=counts,
            illustrations=totals,
            lines=len(rows),
            glyphs=sum(r["visible"] for r in rows),
            frames=sum(len(r["pages"]) for r in rows),
            changed=sum(bool(r["changed"]) for r in rows),
            distinct_rgba=len({x.digest for x in images.values()}),
            unused=sorted(unused),
            sheet=artwork,
            art_frames=frames,
            letters={
                k: dict(
                    actions=sum(r["check"][k]["words"] for r in rows),
                    objects=sum(r["check"][k]["objects"] for r in rows),
                    bytes=sum(r["check"][k]["size"] for r in rows),
                    vocab=v.vocab,
                )
                for k, v in joints.items()
            },
            ledger=ledger,
            art_addresses=addresses,
            cost=receipt(cg, start),
        ),
    )
    print("validated", sha(SOURCE), read(SOURCE)["counts"], len(unused))


if __name__ == "__main__":
    run(sys.argv[1])
