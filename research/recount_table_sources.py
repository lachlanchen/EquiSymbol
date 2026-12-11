"""Recount the held timetable questions from the original GTFS stop and trip records."""
import csv
import io
import json
import re
from collections import defaultdict
from zipfile import ZipFile
from research.table_reasoning_data import ROOT,OUT,DATE,PINS
from research.public_qa_data import sha,write

def main():
    if sha(ROOT/"archived.zip")!=PINS["archived.zip"]:raise ValueError("Unexpected MBTA edition")
    held=json.loads((ROOT/"test-bus.json").read_bytes());meta=json.loads((OUT/"data.json").read_bytes())
    assert sha(ROOT/"test-bus.json")==meta["cohorts"]["test-bus"] and not set(meta["held_routes"])&set(meta["train_routes"])
    needed={trip for row in held for _,_,trip in row["times"]}
    stops=defaultdict(list)
    with ZipFile(ROOT/"archived.zip") as z:
        def rows(n):return csv.DictReader(io.TextIOWrapper(z.open(n+".txt"),encoding="utf-8-sig"))
        for r in rows("stop_times"):
            if r["trip_id"] in needed:stops[r["trip_id"]].append((int(r["stop_sequence"]),r))
        trips={r["trip_id"]:r for r in rows("trips") if r["trip_id"] in needed}
        calendars={r["service_id"]:r for r in rows("calendar")}
        exceptions={r["service_id"]:r["exception_type"] for r in rows("calendar_dates") if r["date"]==DATE}
    def minute(t):return int(t[:2])*60+int(t[3:5])
    for row in held:
        original=[]
        for d,a,trip in row["times"]:
            source=trips[trip];service=source["service_id"];c=calendars.get(service,{})
            assert source["route_id"]==row["route"] and (exceptions.get(service)=="1" or
                (exceptions.get(service)!="2" and c.get("wednesday")=="1" and c["start_date"]<=DATE<=c["end_date"]))
            seq=sorted(stops[trip],key=lambda t:t[0]);f=seq[0][1];l=seq[-1][1]
            assert f["departure_time"]==d+":00" and l["arrival_time"]==a+":00" and f["pickup_type"]!="1" and l["drop_off_type"]!="1"
            original.append((minute(d),d+" → "+a))
        gap=int(re.search(r"提前 (\d+) 分钟",row["questions"][0])[1])
        for q,expected in zip(row["questions"],row["answers"]):
            arrival=minute(re.search(r"\d\d:\d\d",q)[0])
            permitted=[(d,text) for d,text in original if d-arrival>=gap]
            assert min(permitted)[1]==expected
    test=json.loads((ROOT/"test1k.json").read_bytes())
    train=json.loads((ROOT/"train.json").read_bytes())
    used=json.loads((ROOT/"fit-math.json").read_bytes())
    official=json.loads((ROOT/"test-math.json").read_bytes())
    used_tables={train[r["id"]]["table"].strip() for r in used}
    assert all(r["answer"]==test[r["id"]]["answer"] and test[r["id"]]["table"].strip() not in used_tables for r in official)
    write(OUT/"source-recount.json",dict(edition=sha(ROOT/"archived.zip"),service_date=DATE,held_routes=len(held),distinct_trips=len(needed),
           verified_departure_arrival_pairs=sum(len(r["times"]) for r in held),verified_passenger_situations=2*len(held),
           tabmwp_original_answers=len(official),train_table_collisions=0))
if __name__=="__main__":main()
