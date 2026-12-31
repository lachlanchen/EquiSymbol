"""Two support pages and an explicit hole. Keep assessment words off the source path."""

from collections import Counter
import itertools
import sys
from zipfile import ZipFile, ZIP_STORED
import orjson
from research import enroll_stream_parallel as spans
from research.reading_windows import reserve
from research.reading_transfer.overlap import Runs, SOURCE
from research.visual_reading import reserve as printshop
from . import study as s
from .study import c, key
from .acquire import ARCHIVE

norm = reserve.norm
flat = reserve.horizontal
COURSES = {
    "paragraph-arithmetic": (
        "train/inputs.gz",
        "b051cb271d543225d06b8a2d6e38b765e6c453cd48767a63096b746eecd2131f",
    ),
    "reading-quantities": (
        "train/train.gz",
        "8a79e2807998051ddf6d69401bac433423e5c789390720be9d51b8a80ccdaf41",
    ),
    "return-value": ("train/probes.gz", s.REHEARSAL),
}
SQUAD = ".local/squad/train-v1.1.json"
SQUAD_SHA = "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
TRAIN = "train.gz"
INPUTS = "requests.gz"
PRIVATE = "references.gz"
MEDIA = "photos.zip"
PAINT = ("first", "prompt", "second", "together", "whole")


def dependencies():
    return [
        s.R / "population.py",
        s.R / "acquire.py",
        SOURCE,
        "research/reading_windows/reserve.py",
        "research/screen_glass/reserve.py",
        "research/visual_reading/reserve.py",
        "research/answer_transfer/printer.py",
        "research/enroll_stream_parallel.py",
        "research/reading_transfer/overlap.py",
        *[c.check(f, h) for f, h in reserve.SRCS.items()],
        *[c.check(f, h) for f, h in reserve.FACES.items()],
        *(
            c.check(c.BASE / name / "course.json", h)
            for name, (_, h) in COURSES.items()
        ),
        c.check(SQUAD, SQUAD_SHA),
    ]


def inherited(exclusions):
    # The earlier inventory authenticates each article set and the full transfer cohort.
    _, _, docs, queries, counts = reserve.history()
    ids = {k: {str(t["id"]) for t in v} for k, v in exclusions.items()}
    avoid = {k: {norm(t["question"]) for t in v} for k, v in exclusions.items()}
    found = {k: set() for k in ("squad2", "natural_questions")}

    def note(k, uid, q, p):
        uid = str(uid)
        if uid in ids[k]:
            found[k].add(uid)
            # Protect the original spelling as well as the publisher's export.
            queries.add(norm(q))
            docs.add(norm(p))

    for article in c.read(SQUAD, SQUAD_SHA)["data"]:
        for r in article["paragraphs"]:
            for item in r["qas"]:
                note("squad2", item["id"], item["question"], r["context"])

    t = reserve.paths
    path = t.COURSE / "rows.jsonl.gz"
    nq = 0
    for row in c.consume(path, c.read(t.POPULATION)["private"][path.name]):
        if row["corpus"] == "NaturalQuestionsShort":
            note("natural_questions", row["source_id"], row["question"], row["passage"])
            nq += 1
    assert nq
    # Include calibration and prior held reader inventories as exposure.
    previous = {k: len(v & queries) for k, v in avoid.items()}
    for name, (f, h) in COURSES.items():
        stamp = c.read(c.BASE / name / "course.json", h)["files"][f]
        n = 0
        for row in c.consume(c.HOME / name / f, stamp):
            docs.add(norm(row["passage"]))
            queries.add(norm(row["question"]))
            n += 1
        counts[name] = n
    assert counts["rows.jsonl.gz"] == 335002 and counts["train.rows.gz"] == 83148
    print("previous inputs", len(docs), len(queries), flush=True)
    return (
        queries,
        Runs(sorted(docs)),
        dict(
            counts=counts,
            queries=len(queries),
            passages=len(docs),
            nq_rows=nq,
            exclusion_ids_present={k: len(v) for k, v in found.items()},
            published_questions_in_earlier_inventory=previous,
        ),
    )


def extract(record, reasons):
    d = record["question_decomposition"]
    reasons["steps_" + str(len(d))] += 1
    if len(d) != 2:
        return None
    a, b = d
    i, j = (v["paragraph_support_idx"] for v in d)
    paragraphs = record["paragraphs"]
    if not record["answerable"] or i == j or i < 0 or j < 0:
        reasons["unsupported"] += 1
        return None
    p, t = paragraphs[i], paragraphs[j]
    assert (p["idx"], t["idx"]) == (i, j) and p["is_supporting"] and t["is_supporting"]
    first, second = flat(p["paragraph_text"]), flat(t["paragraph_text"])
    prompt, slot, whole = [
        flat(z) for z in (a["question"], b["question"], record["question"])
    ]
    entity, final = flat(a["answer"]), flat(b["answer"])
    if slot.count("#1") != 1 or flat(record["answer"]) != final:
        reasons["structure"] += 1
        return None
    if not (norm(entity) and norm(final) and entity in first and final in second):
        reasons["no_target"] += 1
        return None
    if (
        not 0 < len(prompt) <= 256
        or not 0 < len(whole) <= 256
        or len(slot) - 2 + 96 > 256
        or max(map(len, (entity, final))) > 96
        or len(first) + 1 + len(second) > 4096
    ):
        reasons["size"] += 1
        return None
    return dict(
        id=record["id"],
        ids=[str(v["id"]) for v in d],
        first=first,
        second=second,
        prompt=prompt,
        whole=whole,
        slot=slot,
        entity=entity,
        final=final,
        aliases=[flat(v) for v in record["answer_aliases"]],
    )


def asked(r):
    return (r["prompt"], r["slot"].replace("#1", r["entity"]), r["whole"])


def bodies(r):
    return r["first"], r["second"]


def choose(rows, split, questions, index, guard, extra, painter, counts):
    reasons = Counter()
    kept = []
    missing = Counter()
    used = set()
    for raw in rows:
        reasons["records"] += 1
        r = extract(raw, reasons)
        if r is None:
            continue
        assert r["id"] not in used
        used.add(r["id"])
        qs = asked(r)
        if any(norm(q) in questions for q in qs):
            reasons["question"] += 1
            continue
        if split == "train" and any(norm(q) in extra for q in (*qs, r["slot"])):
            reasons["publisher_list"] += 1
            continue
        if any(index.hit(norm(t)) for t in bodies(r)):
            reasons["passage_47"] += 1
            continue
        if any(guard.overlaps(z) for z in (*bodies(r), *qs)):
            reasons["protected"] += 1
            continue
        if painter:
            bad = {
                z
                for k in ("first", "second", "prompt", "whole", "slot")
                for z in r[k]
                if painter.stamp(z) is None
            }
            if bad:
                missing.update(bad)
                reasons["print"] += 1
                continue
        kept.append(r)
    kept.sort(key=lambda v: key(split, v["id"]))
    reasons["eligible"] = len(kept)
    counts[split] = dict(
        flow=dict(reasons),
        missing_shapes=len(missing),
        excluded_case_shapes=sum(missing.values()),
    )
    return kept


def unique(rows):
    ids = set()
    paragraphs = set()
    for r in rows:
        keys = set(r["ids"])
        docs = set(map(norm, bodies(r)))
        if len(keys) != 2 or len(docs) != 2 or keys & ids or docs & paragraphs:
            continue
        ids.update(keys)
        paragraphs.update(docs)
        yield r


def compatible(a, b, train):
    if (
        2 + max(len(a["first"]), len(b["first"])) + len(a["second"]) + len(b["second"])
        > 4096
    ):
        return False
    if train:
        if norm(a["second"]) == norm(b["second"]) or norm(a["final"]) == norm(
            b["final"]
        ):
            return False
        if a["final"] in b["second"] or b["final"] in a["second"]:
            return False
    return True


def pairs(rows, train):
    used = set()
    for i, a in enumerate(rows):
        if i in used:
            continue
        for j in range(i + 1, len(rows)):
            if j in used:
                continue
            b = rows[j]
            if compatible(a, b, train):
                used.add(j)
                yield [a, b]
                break


def prints(row, painter, photos, keys):
    order = slot = 0
    row["images"] = {}
    for field in PAINT:
        sheet, pos = painter.print(row[field])
        assert len(pos) == len(row[field]) and sheet.mode == "L"
        raw = printshop.encode(sheet, "clean")
        code = c.digest(raw)
        row["images"][field] = code
        order += len(pos)
        slot += 1
        if code not in keys:
            photos.writestr(code, raw)
            keys.add(code)
    return order, slot


def request(group, index):
    me = group[index]
    link = " ".join(z["second"] for z in group)
    before, after = me["slot"].split("#1")
    return dict(
        first=me["first"],
        second=link,
        together=me["first"] + " " + link,
        prompt=me["prompt"],
        prefix=before,
        suffix=after,
        whole=me["whole"],
    )


def prepare(squad, printer, files):
    requests = []
    labels = []
    keys = set()
    media = Counter()
    with ZipFile(s.W / MEDIA, "x", compression=ZIP_STORED) as photos:
        for pair, group in enumerate(squad):
            for j, r in enumerate(group):
                row = request(group, j)
                n = 2 * pair + j
                row.update(i=n, pair=pair, donor=n ^ 1, id=key("public", r["id"]))
                a, b = prints(row, printer, photos, keys)
                media["characters"] += a
                media["images"] += b
                labels.append(
                    dict(
                        i=n,
                        id=row["id"],
                        original=r["id"],
                        components=r["ids"],
                        entity=r["entity"],
                        final=r["final"],
                        aliases=r["aliases"],
                    )
                )
                requests.append(row)
            if pair % 8 == 0:
                print("printed pairs", pair + 1, flush=True)
    files[MEDIA] = c.sha(s.W / MEDIA)
    files[INPUTS] = c.rows(s.W / INPUTS, requests)
    files[PRIVATE] = c.rows(s.W / PRIVATE, labels)
    return dict(
        **media,
        unique=len(keys),
        count=len(labels),
        ids=c.digest("".join(r["id"] for r in requests)),
        structured=sum(
            ">>" in r["prompt"] or ">>" in r["prefix"] + r["suffix"] for r in requests
        ),
    )


def main(pin):
    assert pin == s.EDITION
    t, b = s.begin("population", *dependencies())
    edition = c.read(s.path("edition"), pin)
    c.verify(edition["bindings"])
    guard, _ = spans.protected()
    counts = {}
    printer = printshop.Print("en")
    files = {}
    with ZipFile(c.check(ARCHIVE, edition["archive"])) as archive:

        def content(name):
            return archive.open(edition["members"][name]["file"])

        with content("excluded") as f:
            exclusions = orjson.loads(f.read())
        old, history, summary = inherited(exclusions)
        with content("dev") as f:
            dev = choose(
                map(orjson.loads, f), "dev", old, history, guard, None, printer, counts
            )
        del history, old
        controls = list(unique(dev))
        selected = list(itertools.islice(pairs(controls, False), s.PAIRS))
        counts["dev"].update(nonoverlap=len(controls), pairs=len(selected))
        taken = {norm(q) for r in dev for q in asked(r)}
        index = Runs(sorted({norm(p) for r in dev for p in bodies(r)}))
        exclusion = {norm(z["question"]) for v in exclusions.values() for z in v}
        with content("train") as f:
            train = choose(
                map(orjson.loads, f),
                "train",
                taken,
                index,
                guard,
                exclusion,
                None,
                counts,
            )
        grouped = list(pairs(train, True))
        counts["train"]["pairs"] = len(grouped)
        assert all(
            not index.hit(norm(p))
            and not (set(map(norm, asked(r))) & (taken | exclusion))
            for batch in grouped
            for r in batch
            for p in bodies(r)
        )
        files[TRAIN] = c.rows(s.W / TRAIN, grouped)
    d = prepare(selected, printer, files)
    s.finish(
        "population",
        t,
        b,
        edition=pin,
        previous=summary,
        counts=counts,
        development=d,
        exclusions={k: len(v) for k, v in exclusions.items()},
        files=files,
        qualification=len(selected) >= 16 and len(grouped) >= 512,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
