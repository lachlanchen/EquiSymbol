"""Pin the general vision-language model and original supervised image/question splits."""

import hashlib
import os
import time
import json
from pathlib import Path
import requests
from concurrent.futures import ThreadPoolExecutor
from research.general_chat_data import write

HOME=Path(".local/multimodal")
SOURCES={
 "base":("models","Qwen/Qwen3-VL-2B-Instruct","89644892e4d85e24eaac8bacfd4f463576704203"),
 "chart":("datasets","HuggingFaceM4/ChartQA","b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5"),
 "science":("datasets","derek-thomas/ScienceQA","f18b0a70359ebfb41f658fd564208d0355b013f4"),
}


def download_range_file(url, dest, size, workers):
    """Write verified HTTP ranges at their real offsets. Resume across process exits."""
    ledger = Path(str(dest) + ".ranges")
    if ledger.exists():
        done = {tuple(x) for x in json.loads(ledger.read_text())}
    else:
        prefix = dest.stat().st_size if dest.exists() else 0
        done = {(0, prefix)} if prefix else set()
        write(ledger, sorted(done))
    prefix = max((end for start, end in done if start == 0), default=0)
    block = 8 * 1024**2
    ranges = [(start, min(start + block, size)) for start in range(prefix, size, block)]
    pending = [r for r in ranges if r not in done]
    fd = os.open(dest, os.O_RDWR | os.O_CREAT, 0o644)
    def get(pair):
        start, end = pair
        for attempt in range(4):
            try:
                headers = {"Range": f"bytes={start}-{end-1}", "Accept-Encoding": "identity"}
                with requests.get(url + f"&start={start}", headers=headers, timeout=(15, 90)) as resp:
                    resp.raise_for_status()
                    if resp.headers.get("Content-Range") != f"bytes {start}-{end-1}/{size}":
                        raise ValueError("Unexpected HTTP byte range")
                    body = resp.content
                if len(body) != end - start or os.pwrite(fd, body, start) != len(body):
                    raise IOError("Incomplete source range")
                return pair
            except (requests.RequestException, IOError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    try:
        from concurrent.futures import as_completed
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(get, r) for r in pending]
            for task in as_completed(tasks):
                done.add(task.result())
                os.fdatasync(fd)
                write(ledger, sorted(done))
    finally:
        os.close(fd)


def acquire(item):
    key,(kind,repo,revision)=item
    route=("/data" if kind=="datasets" else "")
    r=requests.get(f"https://huggingface.co/api/{kind}/{repo}/tree/{revision}"+route,timeout=30)
    r.raise_for_status()
    rows=[]
    for rec in r.json():
        if rec["type"]!="file" or rec["path"].startswith("."):continue
        file=rec["path"]
        url=f"https://huggingface.co/{'datasets/' if kind=='datasets' else ''}{repo}/resolve/{revision}/{file}?download=true"
        dest=HOME/key/Path(file).name
        dest.parent.mkdir(parents=True,exist_ok=True)
        temp=dest.with_suffix(dest.suffix+".partial")
        if not dest.exists():
            if rec["size"] >= 16*1024**2:
                download_range_file(url, temp, rec["size"], 12 if key == "base" else 3)
            else:
                with requests.get(url,timeout=(15,90)) as response:
                    response.raise_for_status()
                    temp.write_bytes(response.content)
            path=temp
        else:path=dest
        h=hashlib.sha256();git_hash=hashlib.sha1(f"blob {rec['size']}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda:stream.read(2**20),b""):
                h.update(chunk);git_hash.update(chunk)
        digest=h.hexdigest()
        if path.stat().st_size!=rec["size"] or (digest!=rec["lfs"]["oid"] if rec.get("lfs") else git_hash.hexdigest()!=rec["oid"]):
            raise ValueError(f"Source size or digest differs: {file}")
        if path==temp:temp.replace(dest)
        rows.append(dict(file=file,bytes=rec["size"],sha256=digest))
        print(key,file,rec["size"],flush=True)
    return key,dict(repo=repo,revision=revision,files=rows)


def download():
    with ThreadPoolExecutor(max_workers=3) as pool:
        assets=dict(pool.map(acquire,SOURCES.items()))
    dest=Path("evidence/multimodal/assets.json");dest.parent.mkdir(parents=True,exist_ok=True)
    write(dest,assets)


if __name__=="__main__":
    import fcntl
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--serve-only",action="store_true",help="Install just the pinned visual-language backbone")
    args=parser.parse_args()
    HOME.mkdir(parents=True,exist_ok=True)
    with (HOME/"download.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.serve_only:
            receipt=Path("evidence/multimodal/assets.json")
            expected=json.loads(receipt.read_text())["base"]
            from research.vision_local_files import verify_category
            if not verify_category(HOME,"base",expected):
                _,actual=acquire(("base",SOURCES["base"]))
                if actual!=expected:
                    raise ValueError("Backbone differs from the published model")
        else:
            download()
