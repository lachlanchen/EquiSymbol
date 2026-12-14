"""Separate development paragraphs with one missing group in each eighth."""

from collections import Counter
from hashlib import sha256
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata
from zipfile import ZipFile, ZipInfo
import numpy as np
from radial.stream_shaping import Shaper, UnavailableOutline, versions
from radial.stream_folio import Folio
from research import prepare_stream_pages as source, stream_page_schedule as plan
from research.stream_visual_pretraining import Pages, EDGE
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt


PUB = source.PUBLIC / "restoration"
PRIVATE = source.PRIVATE / "restoration"
RULE = "9473b6056a4f37d184469cd35d015f7ee6f1b7b77a9e1a7bae7a89b631d4568e"
ARCHIVE = "e7015ed425d7379b3bb28eb3db840d8fbae47b0e9a02950a754951062b3edc6b"
SIGNED = "8a9b8377a0b8261a0f619c859e00fa86ba610892b3bd4e5a23e1ef8c4c57ba10"
SCHEDULE = source.PUBLIC / "schedule.json"
PROTOCOL = PUB / "protocol.md"
ROSTER = PUB / "roster.json"
SEED = 8122732
STEPS = (1, 2, 4, 1, 2, 4, 1, 1)
VIEWS = ("standard", "composed")
PACKET = PRIVATE / "sources.zip"
KEYS = PRIVATE / "references.json"
SCRIPT = "research/reserve_stream_page_fill.py"
FILES = (
    SCRIPT,
    "research/stream_page_schedule.py",
    "research/stream_visual_pretraining.py",
    "radial/stream_shaping.py",
    "radial/stream_actions.py",
    "radial/stream_folio.py",
    "radial/stream_selection_base.py",
)


def fixed(pin):
    if (
        not __debug__
        or pin != RULE
        or sha(PROTOCOL) != RULE
        or sha(SCHEDULE) != SIGNED
        or sha(source.SOURCE) != ARCHIVE
    ):
        raise ValueError("Require the registered source protocol")
    return dict(
        protocol=pin,
        source=ARCHIVE,
        schedule=SIGNED,
        engine=versions(),
        unicode=unicodedata.unidata_version,
        files={f: sha(f) for f in FILES},
    )


def start_page(row):
    edges = np.flatnonzero(row >= EDGE)
    first = 0
    for last in [*map(int, edges), len(row)]:
        if last - first >= 160:
            return "".join(map(chr, row[first : min(first + 384, last)]))
        first = last + 1


def sample(shaped, tag):
    n = len(shaped.text)
    rng = np.random.Generator(np.random.PCG64(int(tag[:16], 16)))
    segments = np.array_split(np.arange(n), len(STEPS))
    a = []
    b = []
    for segment, length in zip(segments, STEPS, strict=True):
        eligible = []
        for i in range(int(segment[0]) + 1, int(segment[-1]) - length + 1):
            if all(unicodedata.category(c)[0] in "LN" for c in shaped.text[i : i + length]):
                match = shaped.locate(i, i + length)
                if match and match[1] - match[0] == length:
                    eligible.append((i, match[0]))
        if not eligible:
            return
        i, j = eligible[int(rng.integers(len(eligible)))]
        a.extend(range(i, i + length))
        b.extend(range(j, j + length))
    assert len(a) == len(b) == 16
    assert all(shaped.locate(i, i + 1) == (j, j + 1) for i, j in zip(a, b, strict=True))
    return dict(standard=a, composed=b)


def h(blob):
    return sha256(blob).hexdigest()


def prepare(archive):
    info = source.authenticated(ARCHIVE)
    tested, meta = plan.validation(info)
    assert read(SCHEDULE)["dev"] == meta
    codec, joint = source.lexicon()
    pages = Pages(codec, "dev")
    render = Shaper()
    reports = {}
    records = []
    refs = []
    previous = set()
    for i, (name, history) in enumerate(zip(source.GROUPS, tested, strict=True)):
        counts = Counter()
        forbidden = {int(n) + d for n in history[:, 1] for d in (-1, 0, 1)}
        total = info["dev"]["groups"][name]["pages"]
        order = np.random.Generator(np.random.PCG64(SEED + i)).permutation(total)
        for j in map(int, order):
            if j in forbidden:
                counts["monitor"] += 1
                continue
            raw = pages.pull(np.array([[i, j]], dtype="<u8"))[0]
            text = start_page(raw)
            if text is None:
                counts["too_short"] += 1
                continue
            normalized = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())
            if not normalized or normalized in previous:
                counts["duplicate_or_empty"] += 1
                continue
            try:
                full = render(text)
            except UnavailableOutline:
                counts["outline"] += 1
                continue
            tag = h(("restore/8122732/" + name + "/" + str(j)).encode())
            holes = sample(full, tag)
            if not holes:
                counts["no_intervals"] += 1
                continue
            standard = joint.alphabet.spelling.render(text.encode()).strip_labels()
            assert len(standard) == len(text)
            assert joint.alphabet.spelling.bytes(standard) == text.encode()
            index = len(records)
            images = {}
            for mode, frame in zip(VIEWS, (standard, full.cells), strict=True):
                assert frame == frame.strip_labels()
                blob = frame.framed(columns=32)
                assert Folio.read(blob) == frame
                path = f"{index}/{mode}.png"
                archive.writestr(ZipInfo(path), blob)
                images[mode] = dict(
                    file=path,
                    sha256=h(blob),
                    fingerprint=frame.fingerprint,
                    cells=len(frame),
                    unassigned=sum(joint.known(g) is None for g in frame.cells),
                )
            previous.add(normalized)
            actual = "".join(text[p] for p in holes["standard"])
            assert actual == "".join(full.recover(a, full.cells.take([a])) for a in holes["composed"])
            records.append(
                dict(
                    index=index,
                    source=name,
                    window=j,
                    rank=tag,
                    holes=holes,
                    images=images,
                    passage=h(text.encode()),
                    target=h(actual.encode()),
                )
            )
            refs.append(dict(index=index, text=text, answer=actual))
            counts["eligible"] += 1
            if counts["eligible"] == 32:
                break
        reports[name] = dict(eligible=counts.pop("eligible", 0), events=counts, available=total)
        print(name, reports[name]["eligible"], flush=True)
    return records, refs, reports


def enrolled(pin):
    if not __debug__ or not pin or sha(ROSTER) != pin:
        raise ValueError("Missing source commitment")
    card = read(ROSTER)
    assert card["bindings"] == fixed(RULE) and card["packet"] == sha(PACKET)
    rows = card["rows"]
    assert card["groups"] == sum(v["eligible"] for v in card["counts"].values()) == len(rows)
    with ZipFile(PACKET) as archive:
        expected = {a["file"] for r in rows for a in r["images"].values()}
        assert set(archive.namelist()) == expected and len(archive.namelist()) == len(
            expected
        ) == 2 * len(rows)
    return rows


def load_page(archive, row, mode):
    meta = row["images"][mode]
    blob = archive.read(meta["file"])
    assert h(blob) == meta["sha256"]
    page = Folio.read(blob)
    assert (
        page == page.strip_labels()
        and page.fingerprint == meta["fingerprint"]
        and len(page) == meta["cells"]
    )
    return page


def main(pin):
    start = perf_counter()
    cg = cpu()
    bindings = fixed(pin)
    if ROSTER.exists() or PRIVATE.exists():
        raise FileExistsError("Keep original images and questions")
    with TemporaryDirectory(dir=PRIVATE.parent) as tmp:
        staging = Path(tmp) / "inputs"
        staging.mkdir()
        with ZipFile(staging / PACKET.name, "x") as archive:
            rows, keys, report = prepare(archive)
        write(staging / KEYS.name, keys)
        staging.rename(PRIVATE)
    manifest = dict(
        bindings=bindings,
        counts=report,
        groups=len(rows),
        rows=rows,
        seed=SEED,
        packet=sha(PACKET),
        references=sha(KEYS),
        steps=STEPS,
        cost=receipt(cg, start),
    )
    assert manifest["cost"]["seconds"] <= 5400 and not manifest["cost"]["swap_bytes"]
    write(ROSTER, manifest)
    assert enrolled(sha(ROSTER)) == rows
    print("selected", sha(ROSTER), len(rows), manifest["cost"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
