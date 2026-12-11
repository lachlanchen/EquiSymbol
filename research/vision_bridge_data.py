"""Reserve original tables, pictured passages and new service windows before fitting."""
import csv
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from research.public_qa_data import OUT as QA, WORK, data, norm, page, rank, sha, write
from research.table_reasoning_data import ROOT as TABLE, OUT as PRIOR, PINS, DATE, clock, mins, put, raster, tab_fields
from research.vision_paths import raw_root

OUT = Path("evidence/vision-bridge-v1")
LOCAL = WORK / "vision-bridge"


def read(path):
    return json.loads(path.read_bytes())


def new_buses(earlier):
    routes = {r["route"] for r in earlier}
    used = {t[2] for r in earlier for t in r["times"]}
    with ZipFile(TABLE / "archived.zip") as z:
        def rows(name):
            with z.open(name + ".txt") as stream:
                yield from csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))

        active = {r["service_id"] for r in rows("calendar") if r["wednesday"] == "1" and r["start_date"] <= DATE <= r["end_date"]}
        for r in rows("calendar_dates"):
            if r["date"] == DATE:
                (active.add if r["exception_type"] == "1" else active.discard)(r["service_id"])
        names = {r["stop_id"]: r["stop_name"] for r in rows("stops")}
        trips = {r["trip_id"]: (r["route_id"], r["direction_id"]) for r in rows("trips")
                if r["route_id"] in routes and r["service_id"] in active}
        ends = {}
        for r in rows("stop_times"):
            trip = r["trip_id"]
            if trip not in trips:
                continue
            seq = int(r["stop_sequence"])
            lo, hi = ends.get(trip, ((seq,r), (seq,r)))
            ends[trip] = ((seq,r) if seq < lo[0] else lo, (seq,r) if seq > hi[0] else hi)
    groups = defaultdict(list)
    for trip, ((_, a), (_, b)) in ends.items():
        d, v = mins(a["departure_time"]), mins(b["arrival_time"])
        if a["pickup_type"] != "1" and b["drop_off_type"] != "1" and a["stop_id"] != b["stop_id"] and 300 <= d < v < 1440:
            groups[(*trips[trip], a["stop_id"], b["stop_id"])].append((d,v,trip))
    selected = {}
    for (route, direction, a, b), items in groups.items():
        items.sort()
        for i in range(len(items)-4):
            five = items[i:i+5]
            if any(trip in used for _, _, trip in five):
                continue
            if not all(4 <= q[0]-p[0] <= 100 for p,q in zip(five,five[1:])):
                continue
            key = f"bridge/{route}/{direction}/{a}/{b}/{five[0][2]}"
            order = rank(key)
            if route not in selected or order < selected[route][0]:
                selected[route] = (order, key, a, b, five)
    cases = []
    for route, (_, key, a, b, five) in sorted(selected.items()):
        rng = random.Random(rank(key))
        gap = rng.randint(3,8)
        questions, answers = [], []
        for turn, j in enumerate(rng.sample(range(1,5),2)):
            earliest = five[j-1][0] + rng.randint(1, min(5, five[j][0]-five[j-1][0]))
            start = clock(earliest-gap)
            questions.append(f"我 {start} 到起点，要提前至少 {gap} 分钟候车。最早能乘哪班？请给出发车和终点到达时刻。" if turn == 0
                             else f"如果我 {start} 才到，仍需同样的候车时间，最早能赶上哪班？请给出两个时刻。")
            d,v,_ = next(t for t in five if t[0] >= earliest)
            answers.append(f"{clock(d)} → {clock(v)}")
        title = f"MBTA {route} | {names[a]} to {names[b]} | 4 Nov 2026"
        image = put(raster(title, [["Departure","Arrival"]]+[[clock(d),clock(v)] for d,v,_ in five]))
        cases.append(dict(id=key, route=route, questions=questions, answers=answers, page=image,
                          times=[[clock(d),clock(v),t] for d,v,t in five]))
    return cases, sorted(routes-set(selected))


def prepare():
    assert all(sha(TABLE/k) == v for k,v in PINS.items())
    prior = read(PRIOR/"data.json")
    for name,digest in prior["cohorts"].items():
        assert sha(TABLE/(name+".json")) == digest
    old = read(TABLE/"test-math.json")
    train, test = [read(TABLE/f) for f in ("train.json","test1k.json")]
    fit_bus = read(TABLE/"fit-bus.json")
    bus, excluded = new_buses(read(TABLE/"test-bus.json"))
    def tables(source, count, forbidden, training):
        chosen = []
        for key in sorted(source, key=lambda k: rank(("bridge-fit/" if training else "tabmwp/")+k)):
            row = source[key]
            cells = tab_fields(row)
            sig = norm(row["table"])
            if cells is None or sig in forbidden:
                continue
            if training and not (10 <= len(row["solution"].strip()) <= 900):
                continue
            forbidden.add(sig)
            output = dict(id=key, page=put(raster(row["table_title"] or "Table",cells)),
                          question=row["question"]+"\nGive the final numeric answer.", answer=row["answer"])
            if training:
                output["worked"] = row["solution"].strip()+"\nFinal answer: "+row["answer"]
            chosen.append(output)
            if len(chosen)==count:
                return chosen
        raise ValueError("Insufficient distinct numeric tables")
    maths = tables(train,512,{norm(r["table"]) for r in test.values()},True)
    held_math = tables(test,96,{norm(test[r["id"]]["table"]) for r in old},False)
    old_ids = set(read(QA/"reservation.json")["ids"]) | set(read(Path("evidence/visual-residual-v1/registration.json"))["ids"])
    blocked = set(read(QA/"overlap.json")["matches"])
    fresh = sorted((r for r in data() if r["task"]=="xquad" and r["id"] not in old_ids|blocked),key=lambda r:rank(r["id"]))[:32]
    reading = [dict(id=r["id"],page=put(page(r["passage"])),question="问题："+r["question"]+"\n请仅用原文中最短的连续片段回答。",answer=r["gold"]) for r in fresh]
    cmrc = raw_root()/"cmrc2018/cmrc2018_train.json"
    blocked_passages = {norm(r["passage"]) for r in fresh}
    passages = {}
    for doc in read(cmrc)["data"]:
        for p in doc["paragraphs"]:
            if norm(p["context"]) in blocked_passages or not 50 <= len(p["context"]) <= 460:
                continue
            for q in p["qas"]:
                if q["answers"] and q["answers"][0]["text"] in p["context"] and q["answers"][0]["text"].strip():
                    passages.setdefault(norm(p["context"]), (p["context"],q))
                    break
    cm = []
    for passage,q in sorted(passages.values(),key=lambda item:rank("bridge-cmrc/"+item[1]["id"]))[:512]:
        cm.append(dict(id=q["id"],page=put(page(passage)),question="问题："+q["question"]+"\n请只写原文中的答案。",answer=q["answers"][0]["text"]))
    assert len(cm)==512 and len(reading)==32 and len(bus)>0
    assert not {r["route"] for r in fit_bus} & {r["route"] for r in bus}
    fit_pages={r["page"] for r in fit_bus+maths+cm}
    assert not fit_pages & {r["page"] for r in held_math+reading+bus}
    assert not {r["page"] for r in read(TABLE/"test-bus.json")} & {r["page"] for r in bus}
    sets={"math-fit":maths,"reading-fit":cm,"bus-fit":fit_bus,"math":held_math,"reading":reading,"bus":bus}
    for name, records in sets.items():
        write(LOCAL/(name+".json"),records)
    write(OUT/"data.json",dict(protocol=sha(OUT/"protocol.md"),sources={**PINS,"cmrc_train":sha(cmrc)},
        counts={k:len(v) for k,v in sets.items()},excluded_routes=excluded,
        manifests={k:sha(LOCAL/(k+".json")) for k in sets},held_ids={k:[r["id"] for r in sets[k]] for k in ("math","reading","bus")}))
    print({k:len(v) for k,v in sets.items()},flush=True)


def cohort(name):
    p = LOCAL/(name+".json")
    if sha(p) != read(OUT/"data.json")["manifests"][name]:
        raise ValueError("Source manifest changed: "+name)
    return read(p)


if __name__=="__main__":
    prepare()
