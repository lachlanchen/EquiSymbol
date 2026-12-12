"""Acquire public training shards by immutable repository revision and LFS SHA-256."""
import concurrent.futures
import hashlib
import os
from pathlib import Path
import time
from urllib.parse import quote
import requests

from research.stream_legend import ROOT,EVIDENCE,sha,write,read

DOWNLOAD=ROOT/"corpus"
SOURCES={
    "wiki":("wikimedia/wikipedia","b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
            [f"20231101.zh/train-{n:05d}-of-00006.parquet" for n in range(6)]+
            [f"20231101.en/train-{n:05d}-of-00041.parquet" for n in (0,14)]),
    "education":("HuggingFaceTB/smollm-corpus","3ba9d605774198c5868892d7a8deda78031a781f",
            ["fineweb-edu-dedup/train-00000-of-00234.parquet","cosmopedia-v2/train-00000-of-00104.parquet"]),
    "csg":("opencsg/Fineweb-Edu-Chinese-V2.1","a5b574efa48beb3a8f6887ef0b093becf004328b",
            [f"4_5/{i:06d}.parquet" for i in range(128)]),
    "assistant":("OpenAssistant/oasst2","179dd21fc55192153d94adb0e0ce8f69e222bf75",
            ["data/train-00000-of-00001-88ba0162028a73fc.parquet"]),
    "cqia":("m-a-p/COIG-CQIA","8b55868c6168adf86c30e7ca0f782cca1c514297",["COIG-CQIA-full.jsonl"]),
    "instructions":("HuggingFaceTB/smoltalk","5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
            [f"data/smol-magpie-ultra/train-{i:05d}-of-00006.parquet" for i in range(4)]+
            ["data/smol-constraints/train-00000-of-00001.parquet","data/smol-summarize/train-00000-of-00001.parquet"]),
}


def catalog(key):
    repo,rev,names=SOURCES[key]
    url=f"https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true"
    response=requests.get(url,timeout=45)
    response.raise_for_status()
    data=response.json()
    if data["sha"]!=rev or data.get("gated"):
        raise ValueError(repo)
    records={r["rfilename"]:r for r in data["siblings"]}
    entries=[]
    for name in names:
        r=records[name]
        entries.append(dict(key=key,repo=repo,sha=rev,name=name,size=r["size"],sha256=r["lfs"]["sha256"]))
    return entries


def get_file(spec):
    dest=DOWNLOAD/spec["key"]/spec["name"]
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+".part")
    if dest.exists():
        if sha(dest)!=spec["sha256"]:
            raise ValueError("Unexpected content at "+dest.name)
        return dest
    url="https://huggingface.co/datasets/{}/resolve/{}/{}".format(spec["repo"],spec["sha"],quote(spec["name"]))
    for attempt in range(5):
        try:
            position=tmp.stat().st_size if tmp.exists() else 0
            if position<spec["size"]:
                headers={"Range":f"bytes={position}-"} if position else {}
                with requests.get(url,stream=True,headers=headers,timeout=(20,90)) as resp:
                    if resp.status_code not in (200,206):
                        raise OSError("HTTP "+str(resp.status_code))
                    if resp.status_code==206 and not resp.headers["Content-Range"].startswith(f"bytes {position}-"):
                        raise OSError("Unexpected byte range")
                    with tmp.open("ab" if resp.status_code==206 else "wb") as f:
                        for part in resp.iter_content(1024*1024):
                            f.write(part)
            if tmp.stat().st_size==spec["size"] and sha(tmp)==spec["sha256"]:
                os.replace(tmp,dest)
                print("verified",spec["key"],spec["name"],spec["size"],flush=True)
                return dest
            if tmp.stat().st_size>=spec["size"]:
                tmp.rename(tmp.with_name(tmp.name+".corrupt-"+str(time.time_ns())))
            raise OSError("Incomplete file")
        except (OSError,requests.exceptions.RequestException) as e:
            print("retry",spec["key"],dest.name,attempt+1,type(e).__name__,flush=True)
            time.sleep(2**attempt)
    raise RuntimeError("Unverified "+str(dest.name))


def main():
    entries=[]
    for key in ("assistant","cqia","wiki","education","instructions","csg"):
        entries.extend(catalog(key))
    print(len(entries),sum(x["size"] for x in entries),flush=True)
    write(DOWNLOAD/"plan.json",entries)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        paths=list(pool.map(get_file,entries))
    if len(paths)!=len(entries):
        raise ValueError("Incomplete plan")
    write(EVIDENCE/"corpus-sources.json",dict(source=sha(Path(__file__)),shards=entries,
        total_bytes=sum(x["size"] for x in entries)))


if __name__=="__main__":
    main()
