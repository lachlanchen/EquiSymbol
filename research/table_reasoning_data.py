"""Render real study tables and reserve route-disjoint pairs of passenger queries."""
import csv
import io
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont
from research.public_qa_data import WORK, norm, rank, sha, write

ROOT=WORK/"table"
OUT=Path("evidence/table-reasoning-v1")
DATE="20261104"
FONT=Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
PINS={"archived.zip":"b447f1a94ac3941111df2cac2570db50cfb31a962d575824ae2263373ca7dc76",
      "train.json":"63e57d9a212740f080d4e08657d7aeda3d9f95b26c74a1bdfd9c576846d9b828",
      "test1k.json":"bf34a84d359c48ba8f401c49f65363858a8a63530921d319b175550e1f352f69"}

def raster(title,table):
    font=ImageFont.truetype(str(FONT),22)
    def length(s):
        return font.getlength(s)
    widths=[min(425,max(84,int(max(length(c) for c in col))+28)) for col in zip(*table,strict=True)]
    def wraps(s,w):
        lines=[];line=""
        for token in s.split():
            trial=(line+" "+token).strip()
            if length(trial)>w and line:
                lines.append(line);line=token
            else:line=trial
        lines.append(line)
        return lines
    width=max(510,sum(widths)+32)
    titles=wraps(title,width-32)
    content=[[wraps(cell,w-20) for cell,w in zip(row,widths)] for row in table]
    h=24+30*len(titles)+sum(12+29*max(map(len,row)) for row in content)
    im=Image.new("RGB",(width,h),"white");d=ImageDraw.Draw(im);y=8
    for s in titles:d.text((16,y),s,fill="black",font=font);y+=30
    for ri,row in enumerate(content):
        x=16;height=12+29*max(map(len,row))
        for cell,w in zip(row,widths):
            d.rectangle((x,y,x+w,y+height),outline="#869097",fill="#e7eef2" if ri==0 else "white")
            for k,s in enumerate(cell):d.text((x+9,y+4+29*k),s,font=font,fill="black")
            x+=w
        y+=height
    return im

def put(im):
    import hashlib
    buffer=io.BytesIO();im.save(buffer,format="PNG");b=buffer.getvalue();h=hashlib.sha256(b).hexdigest()
    p=ROOT/"pages"/(h+".png")
    if not p.exists():p.write_bytes(b)
    return h

def clock(m):
    return f"{m//60:02d}:{m%60:02d}"

def mins(s):
    h,m,sec=map(int,s.split(":"))
    return 60*h+m if sec==0 and h<24 else -1

def schedule_windows():
    with ZipFile(ROOT/"archived.zip") as z:
        def read(name):
            with z.open(name+".txt") as raw:
                yield from csv.DictReader(io.TextIOWrapper(raw,encoding="utf-8-sig"))
        services={r["service_id"] for r in read("calendar") if r["wednesday"]=="1" and r["start_date"]<=DATE<=r["end_date"]}
        for r in read("calendar_dates"):
            if r["date"]==DATE:
                if r["exception_type"]=="1":services.add(r["service_id"])
                else:services.discard(r["service_id"])
        routes={r["route_id"] for r in read("routes") if r["route_type"]=="3"}
        trips={r["trip_id"]:(r["route_id"],r["direction_id"]) for r in read("trips") if r["service_id"] in services and r["route_id"] in routes}
        names={r["stop_id"]:r["stop_name"] for r in read("stops")}
        first={};last={}
        for r in read("stop_times"):
            t=r["trip_id"]
            if t not in trips:continue
            seq=int(r["stop_sequence"])
            if t not in first or seq<first[t][0]:first[t]=(seq,r["stop_id"],r["departure_time"],r["pickup_type"])
            if t not in last or seq>last[t][0]:last[t]=(seq,r["stop_id"],r["arrival_time"],r["drop_off_type"])
    groups=defaultdict(list)
    for t,(route,direction) in trips.items():
        if t not in first or t not in last:continue
        _,a,dep,pickup=first[t];_,b,arr,drop=last[t]
        if a==b or pickup=="1" or drop=="1":continue
        d,v=mins(dep),mins(arr)
        if 5*60<=d<v<24*60:groups[route,direction,a,b].append((d,v,t))
    windows=defaultdict(list)
    for (route,direction,a,b),times in groups.items():
        times.sort()
        for start in range(0,len(times)-4,2):
            win=times[start:start+5]
            if any(not 4<=q[0]-p[0]<=100 for p,q in zip(win,win[1:])):continue
            k=f"{route}/{direction}/{a}/{b}/{win[0][2]}"
            windows[route].append((k,names[a],names[b],win))
    route_order=sorted(windows,key=lambda k:rank("route/"+k))
    held=set(route_order[:32])
    train=[(route,w) for route in route_order if route not in held for w in windows[route]]
    train.sort(key=lambda v:rank("window/"+v[1][0]))
    test=[(r,min(windows[r],key=lambda w:rank("window/"+w[0]))) for r in route_order[:32]]
    def make(row,held):
        route,(k,a,b,times)=row
        rng=random.Random(int(rank(k),16))
        j1,j2=rng.sample(range(1,5),2)
        questions=[];answers=[]
        margin=rng.randrange(3,9)
        for idx,j in enumerate((j1,j2)):
            prev,dep=times[j-1][0],times[j][0]
            threshold=prev+rng.randint(1,min(5,dep-prev))
            arrival=threshold-margin
            candidate=next(t for t in times if t[0]>=arrival+margin)
            assert candidate==times[j]
            start=clock(arrival)
            if held:
                q=(f"我在 {start} 到站，必须至少提前 {margin} 分钟候车。图中第一趟能坐上的车几点发车、几点到终点？" if idx==0 else
                   f"保持刚才的候车要求，我改成 {start} 到站。请重新给出最早可乘班次的发车和到达时间。")
            else:
                q=(f"看时刻表。我 {start} 抵达起点，要比发车至少早 {margin} 分钟。写出首个符合条件的出发和到达时刻。" if idx==0 else
                   f"改为 {start} 抵达，同样的提前量，哪班最早？给出发车和抵达时刻。")
            questions.append(q);answers.append(clock(candidate[0])+" → "+clock(candidate[1]))
        table=[["Departure","Arrival"]]+[[clock(d),clock(v)] for d,v,t in times]
        title=f"MBTA {route} | {a} to {b} | 4 Nov 2026"
        return dict(id=k,route=route,page=put(raster(title,table)),questions=questions,answers=answers,
                    times=[[clock(d),clock(v),t] for d,v,t in times])
    return [make(v,False) for v in train[:512]],[make(v,True) for v in test]

def tab_fields(r):
    table=[[c.strip() for c in line.split("|")] for line in r["table"].strip().splitlines()]
    if not 2<=len(table)<=11 or not 2<=len(table[0])<=5 or any(len(t)!=len(table[0]) for t in table):return None
    if any(len(c)>85 or any(len(w)>25 for w in c.split()) for row in table for c in row):return None
    if r["ques_type"]!="free_text" or not re.fullmatch(r"-?\d+(?:\.\d+)?",r["answer"].replace(",","").strip()):return None
    if len(r["question"])>650:return None
    return table

def table_questions():
    train,test=[json.loads((ROOT/(name+".json")).read_bytes()) for name in ["train","test1k"]]
    def tablekey(r):return norm(r["table"])
    held_tables={tablekey(r) for r in test.values()}
    def choose(rows,n,training):
        result=[];used=set()
        for key in sorted(rows,key=lambda i:rank("tabmwp/"+i)):
            r=rows[key];tab=tab_fields(r);sig=tablekey(r)
            if tab is None or sig in used or (training and sig in held_tables):continue
            used.add(sig)
            result.append(dict(id=key,page=put(raster(r["table_title"] or "Table",tab)),
              question=r["question"]+"\nGive the final numeric answer.",answer=r["answer"]))
            if len(result)==n:break
        return result
    return choose(train,512,True),choose(test,120,False)

def main():
    if not all(sha(ROOT/k)==v for k,v in PINS.items()):raise ValueError("Unexpected source bytes")
    (ROOT/"pages").mkdir(exist_ok=True)
    schedule,held=schedule_windows();text,official=table_questions()
    assert list(map(len,(schedule,held,text,official)))==[512,32,512,120]
    assert not {r["route"] for r in schedule}&{r["route"] for r in held}
    assert not {r["page"] for r in schedule+text}&{r["page"] for r in held+official}
    for name,x in [("fit-bus",schedule),("test-bus",held),("fit-math",text),("test-math",official)]:write(ROOT/(name+".json"),x)
    write(OUT/"data.json",dict(files=PINS,font=sha(FONT),cohorts={n:sha(ROOT/(n+".json")) for n in ("fit-bus","test-bus","fit-math","test-math")},
          train_routes=sorted({r["route"] for r in schedule}),held_routes=[r["route"] for r in held],
          official_ids=[r["id"] for r in official],protocol=sha(OUT/"protocol.md")))
if __name__=="__main__":main()
