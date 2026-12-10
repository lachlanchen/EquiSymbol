"""Exercise a running loopback release, reporting both acceptance and backpressure."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def request(base, route, payload=None):
    data=None if payload is None else json.dumps(payload).encode()
    req=Request(base+route,data=data,headers={"Content-Type":"application/json"})
    start=time.perf_counter()
    try:
        with urlopen(req,timeout=12) as response:status,body=response.status,json.load(response)
    except HTTPError as e:
        status,body=e.code,json.load(e)
    return status,body,time.perf_counter()-start


def check(base):
    status,health,_=request(base,"/healthz")
    assert status==200
    results={}
    for route,params in [("/v1/next-token",{"prompt":"import ","k":5}),
                         ("/v1/completions",{"prompt":"def parse(","max_new_tokens":32,"seed":341})]:
        status,expected,_=request(base,route,params)
        assert status==200
        times=[]
        for _ in range(50):
            status,body,delay=request(base,route,params)
            assert status==200 and body==expected
            times.append(delay)
        results[route]={"n":len(times),"median_ms":1000*statistics.median(times),
                        "p95_ms":1000*sorted(times)[47],"request":params,
                        "response_sha256":hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()}
    load={"prompt":"class Reader:","seed":12,"max_new_tokens":96}
    with ThreadPoolExecutor(8) as pool:
        replies=list(pool.map(lambda _:request(base,"/v1/completions",load),range(8)))
    counts=Counter(code for code,_,_ in replies)
    if 200 not in counts or any(c not in (200,429,503) for c in counts):
        raise AssertionError(counts)
    if request(base,"/healthz")[0]!=200:raise AssertionError("Worker unavailable after burst")
    return dict(health=health,sequential=results,burst_statuses=counts,burst_requests=8)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--base",default="http://127.0.0.1:8178")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    r=check(args.base)
    if args.output:args.output.write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2))
