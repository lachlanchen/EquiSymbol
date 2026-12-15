"""Enroll further pages, excluding the preceding four cohorts at native and optical resolution."""

from collections import Counter
from contextlib import ExitStack
from time import perf_counter
import sys

from research import stream_written_cases as plan, stream_shelf as shelf
from research import enroll_ilm_pointer as earlier
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows

h = earlier.h
BASE = earlier.BASE / "width"
LOCAL = earlier.LOCAL / "width"
PROTOCOL = "4c33c30e4f11ac432e4c38a473b031e7e99469086fbb96e751a998d7916f5985"
PAST = "22bed0cfef8002ec71451b7c75c07033904ee18babc0cc1b7820ccc9d3b4d821"
REG = BASE / "panel.json"
PROMPTS = LOCAL / "prompts.jsonl.gz"
LABELS = LOCAL / "key.jsonl.gz"
SPLITS, LAYOUTS = earlier.SPLITS, earlier.LAYOUTS
Edition, project = earlier.Edition, earlier.project
unpack, build = earlier.unpack, earlier.build


def required(pin=PROTOCOL):
    if not __debug__ or pin != PROTOCOL or sha(BASE / "protocol.md") != pin:
        raise ValueError("Need prospective study")
    return dict(
        study=pin,
        earlier=earlier.authorize(PAST)["bindings"],
        past=PAST,
        script=sha(__file__),
        predecessor=sha(earlier.__file__),
        generator=sha(earlier.earlier.__file__),
    )


def exposures():
    seen = earlier.exposures()
    _, q, groups, heads, _, _, pictures, planes = seen
    doc = earlier.authorize(PAST)
    for key, item in zip(load_rows(earlier.LABELS, doc["labels"]), doc["cases"], strict=True):
        assert item["family"] == h(key["family"]) and item["pictures"] == key["images"]
        groups.add(key["family"])
        heads.add(key["head"])
        pictures.update(key["images"])
        planes.update(key["planes"])
        q.update(r["question"] for r in item["questions"])
    return seen


def authorize(pin):
    if not __debug__ or sha(REG) != pin:
        raise ValueError("Verify reservation first")
    doc = read(REG)
    if required() != doc["bindings"] or sha(PROMPTS) != doc["prompts"]:
        raise ValueError("Inputs or code changed")
    return doc


def requests(pin):
    doc = authorize(pin)
    for r, p in zip(load_rows(PROMPTS, doc["prompts"]), doc["cases"], strict=True):
        assert (r["split"], r["ordinal"]) == (p["split"], p["ordinal"])
        yield r


def main(protocol):
    start = perf_counter()
    root = cpu()
    if any(f.exists() for f in (PROMPTS, LABELS, REG)):
        raise FileExistsError("Reserved")
    bindings = required(protocol)
    src = plan.Sources()
    seen = exposures()
    used = (set(), set(), set())
    cases = []
    counts = {}
    with ExitStack() as stack:
        store = stack.enter_context(shelf.reader())
        for part in SPLITS:
            stats = Counter()
            volume = Edition(part, store, stack)
            cases.extend(build(src, volume, seen, used, stats))
            counts[part] = dict(stats)
            print(part, stats, flush=True)
    _, q, groups, heads, _, _, pictures, planes = seen
    allq = [v["question"] for x, _ in cases for v in x["questions"]]
    assert not q.intersection(allq) and len(set(allq)) == len(allq)
    for name, denied, multi in [
        ("family", groups, False),
        ("head", heads, False),
        ("images", pictures, True),
        ("planes", planes, True),
    ]:
        values = [v for _, k in cases for v in (k[name] if multi else [k[name]])]
        assert not denied.intersection(values) and len(values) == len(set(values))
    a = save_rows(PROMPTS, (x for x, _ in cases))
    b = save_rows(LABELS, (k for _, k in cases))
    assert list(zip(load_rows(PROMPTS, a), load_rows(LABELS, b), strict=True)) == cases
    eligible = all(counts[p].get("retained", 0) >= 128 for p in SPLITS)
    cost = receipt(root, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        REG,
        dict(
            bindings=bindings,
            counts=counts,
            prompts=a,
            labels=b,
            cases=[project(x, k) for x, k in cases],
            qualified=eligible,
            cost=cost,
        ),
    )
    print(sha(REG), eligible, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
