"""Create source-separated calibration and evaluation pictures for a learned visual gate."""
from pathlib import Path

from research.public_qa_data import OUT as QA, WORK, data, norm, page, rank, sha, write
from research.table_reasoning_data import ROOT as TABLE, PINS, put, raster, tab_fields
from research.vision_bridge_data import cohort, new_buses, read
from research.vision_paths import raw_root

OUT = Path("evidence/learned-visual-strength-v1")
LOCAL = WORK / "learned-strength"
MID = WORK / "vision-midpoint"


def select_tables(source, blocked, count, salt):
    rows = []
    for key in sorted(source, key=lambda i: rank(salt+i)):
        r = source[key]
        signature = norm(r["table"])
        cells = tab_fields(r)
        if cells and signature not in blocked:
            blocked.add(signature)
            rows.append(dict(id=key, page=put(raster(r["table_title"] or "Table", cells)),
                             question=r["question"]+"\nGive the final numeric answer.", answer=r["answer"]))
            if len(rows) == count:
                break
    return rows


def paragraphs(path):
    return [p for d in read(path)["data"] for p in d["paragraphs"]]


def select_passages(source, blocked, taken, limit):
    rows = []
    for p in sorted(source, key=lambda p: rank("visual-strength/"+p["qas"][0]["id"])):
        body = p["context"]
        if norm(body) in blocked or not 50 <= len(body) <= 460:
            continue
        q = next((q for q in p["qas"] if any(a["text"].strip() and a["text"] in body for a in q["answers"])), None)
        if not q:
            continue
        image = put(page(body))
        if image in taken:
            continue
        blocked.add(norm(body))
        taken.add(image)
        rows.append(dict(id=q["id"], page=image, question="问题："+q["question"]+"\n请只写原文中的答案。",
                         answer=[a["text"] for a in q["answers"] if a["text"].strip() and a["text"] in body]))
        if len(rows) == limit:
            break
    return rows


def prepare():
    assert all(sha(TABLE/k) == v for k,v in PINS.items())
    train, test = [read(TABLE/f) for f in ("train.json", "test1k.json")]
    earlier_fit = cohort("math-fit")+read(TABLE/"fit-math.json")
    earlier_test = cohort("math")+read(TABLE/"test-math.json")+read(MID/"math.json")
    train_signatures = {norm(train[r["id"]]["table"]) for r in earlier_fit}
    excluded = {norm(r["table"]) for r in test.values()} | train_signatures
    cal_math = select_tables(train, excluded, 96, "visual-strength-cal/")
    test_math = select_tables(test, {norm(test[r["id"]]["table"]) for r in earlier_test} | train_signatures,
                              160, "tabmwp/")
    train_bus = cohort("bus-fit")
    old_bus = read(TABLE/"test-bus.json")+cohort("bus")+read(MID/"bus.json")
    cal_bus = sorted(new_buses(train_bus)[0], key=lambda r: rank(r["id"]))[:48]
    test_bus, absent_routes = new_buses(old_bus)
    assert not {r["route"] for r in cal_bus} & {r["route"] for r in test_bus}
    used_trips = {t[2] for r in old_bus+train_bus for t in r["times"]}
    trips = [t[2] for r in cal_bus+test_bus for t in r["times"]]
    assert not set(trips) & used_trips and len(set(trips)) == len(trips)
    old_reading = cohort("reading-fit")+cohort("reading")+read(MID/"reading.json")
    occupied = {r["page"] for r in earlier_fit+earlier_test+train_bus+old_bus+old_reading}
    prior_pages = occupied.copy()
    cmrc = raw_root()/"cmrc2018"
    paths = [cmrc/("cmrc2018_"+s+".json") for s in ("train","dev")]
    training, dev = map(paragraphs, paths)
    cal_reading = select_passages(training, {norm(p["context"]) for p in dev}, occupied, 48)
    test_reading = select_passages(dev, {norm(p["context"]) for p in training}, occupied, 64)
    blocked = set(read(QA/"reservation.json")["ids"]) | set(read(QA/"overlap.json")["matches"])
    blocked.update(read(Path("evidence/visual-residual-v1/registration.json"))["ids"])
    blocked.update(r["id"] for r in old_reading)
    xquad = []
    for r in sorted(data(), key=lambda r: rank(r["id"])):
        if r["task"] != "xquad" or r["id"] in blocked:
            continue
        image = put(page(r["passage"]))
        if image not in occupied:
            occupied.add(image)
            xquad.append(dict(id=r["id"], page=image, question="问题："+r["question"]+"\n请仅用原文中最短的连续片段回答。", answer=r["gold"]))
        if len(xquad) == 32:
            break
    sets = dict(calibration=dict(math=cal_math, reading=cal_reading, bus=cal_bus),
                held=dict(math=test_math, reading=test_reading, xquad=xquad, bus=test_bus))
    pages = [r["page"] for groups in sets.values() for records in groups.values() for r in records]
    assert len(set(pages)) == len(pages) and not set(pages) & prior_pages
    for split, groups in sets.items():
        write(LOCAL/(split+".json"), groups)
    write(OUT/"sources.json", dict(protocol=sha(OUT/"protocol.md"), collector=sha(__file__), inputs=PINS,
          cmrc={p.name:sha(p) for p in paths}, excluded_held_routes=absent_routes,
          files={split:sha(LOCAL/(split+".json")) for split in sets},
          cases={s:{k:[{f:r[f] for f in ("id","page")} for r in v] for k,v in g.items()} for s,g in sets.items()}))
    print({s:{k:len(v) for k,v in g.items()} for s,g in sets.items()})


def sources(split):
    record = read(OUT/"sources.json")
    path = LOCAL/(split+".json")
    assert sha(path) == record["files"][split] and sha(__file__) == record["collector"]
    return read(path)


if __name__ == "__main__":
    prepare()
