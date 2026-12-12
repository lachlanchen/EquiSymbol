"""Write opaque test queries as bare mixed tapes. The readings stay separate."""

from __future__ import annotations
import time
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from radial.stream_exchange import dumps, loads
from radial.stream_folio import Folio
from research.stream_legend import write, read, sha
from research.stream_bronze import (
    authenticate,
    LOCAL,
    PUBLIC,
    safe,
    receipt,
    lines,
    art,
    projection,
    imported,
    HAN,
    digest,
    language,
)
from research.train_stream_recurrence import SOURCE, PLAN, signature
from research.stream_exam_kit import save_rows

RESERVE = PUBLIC / "episodes.json"
ARCHIVE = LOCAL / "episodes.zip"
KEY = LOCAL / "targets.jsonl.gz"
QUERY = LOCAL / "requests.jsonl.gz"


def cohort():
    known = set(lines("train")) | set(lines("background"))
    included = {}
    for i, s in enumerate(lines("test")):
        if s not in known:
            included.setdefault(s, i)
    types = {}
    for s, i in included.items():
        for c in dict.fromkeys(projection(s)):
            if HAN.fullmatch(c):
                types.setdefault(c, []).append(i)
    return types


def seal_rows(joint, images, documents):
    shapes = sorted(images.values(), key=lambda c: c.digest)
    for k, (c, ids) in enumerate(cohort().items()):
        source = [documents[i] for i in ids]
        candidates = [g for g in shapes if all(g not in r[0].cells for r in source)]
        swap = candidates[k % len(candidates)]
        if joint.known(swap) is not None:
            raise ValueError("substitution must be anonymous")
        query = []
        answers = []
        blobs = []
        for line, (cells, s, _, _) in zip(ids, source, strict=True):
            slots = [i for i, ch in enumerate(s) if ch == c]
            stripped = cells.strip_labels()
            before = joint.alphabet.spelling.cell(c).anonymous()
            if slots != [i for i, glyph in enumerate(stripped.cells) if glyph == before]:
                raise ValueError("ambiguous canonical pixels")
            page = Folio(tuple(swap if cell == before else cell for cell in stripped.cells))
            wire = dumps(joint.encode(page))
            visible = joint.read(loads(wire, joint)).cells.strip_labels()
            assert visible == page
            assert before not in visible.cells
            assert slots == [i for i, v in enumerate(visible.cells) if swap == v]
            query.append(dict(member=digest(wire), surface=visible.fingerprint, cells=len(visible)))
            answers.append(dict(ordinal=line, slots=slots))
            blobs.append(wire)
        yield dict(id=k, shape=swap.digest, cases=query), dict(id=k, answer=c, source=answers), blobs


def check(pin):
    if not pin or sha(RESERVE) != pin:
        raise ValueError("External panel digest required")
    h = read(RESERVE)
    if (
        h["study"] != PLAN
        or h["material"] != SOURCE
        or h["code"] != sha(__file__)
        or signature() != h["inputs"]
        or sha(ARCHIVE) != h["zip"]
        or sha(QUERY) != h["queries"]
    ):
        raise ValueError("Different source panel")
    return h


def main(pin):
    start = time.perf_counter()
    cg = safe()
    if pin != SOURCE or RESERVE.exists() or sha(PUBLIC / "learner.md") != PLAN:
        raise ValueError("Reserved study only")
    h = authenticate(pin)
    _, joint = language()
    images = art()
    documents = [imported(joint.alphabet.spelling, images, row) for row in lines("test")]
    queries = []
    keys = []
    files = set()
    sites = 0
    with ZipFile(ARCHIVE, "x", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        for q, k, blobs in seal_rows(joint, images, documents):
            for case, blob in zip(q["cases"], blobs, strict=True):
                if case["member"] not in files:
                    archive.writestr(case["member"] + ".eqg", blob)
                    files.add(case["member"])
            queries.append(q)
            keys.append(k)
            sites += sum(len(v["slots"]) for v in k["source"])
            if len(queries) % 200 == 0:
                print("prepared", len(queries), sites, len(files), round(time.perf_counter() - start, 1))
    letters = {i["ordinal"] for r in keys for i in r["source"]}
    n = h["counts"]["unique_primary"]
    write(
        RESERVE,
        dict(
            study=PLAN,
            material=pin,
            code=sha(__file__),
            inputs=signature(),
            types=len(queries),
            multi=sum(len(z["cases"]) >= 2 for z in queries),
            eligible_inscriptions=n,
            with_ideographs=len(letters),
            positions=sites,
            questions=sum(len(z["cases"]) for z in queries),
            images=len({z["shape"] for z in queries}),
            files=len(files),
            zip=sha(ARCHIVE),
            queries=save_rows(QUERY, queries),
            private_targets=save_rows(KEY, keys),
            cost=receipt(cg, start),
        ),
    )
    g = read(RESERVE)
    print(
        "reserved", sha(RESERVE), g["types"], g["multi"], g["positions"], g["questions"], n, len(letters)
    )


if __name__ == "__main__":
    main(sys.argv[1])
