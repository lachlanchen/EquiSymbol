"""Verify corpus spans and independently check the automaton on short random corpora."""
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from research.chat_assets import checksum
from research.extended.data import OUT, ROOT
from research.story.data import Codec, key
from research.story.train import write


def scan(exe,queries,corpus,work):
    q=work/"queries.txt"
    q.write_text("".join(" ".join(map(str,[len(row),*row]))+"\n" for row in queries))
    out=subprocess.check_output([str(exe),str(q),str(corpus)],text=True)
    return [tuple(map(int,s.split())) for s in out.splitlines()]


def fixtures(exe,work):
    rng=np.random.default_rng(20261211)
    for i in range(32):
        docs=[rng.integers(4,size=rng.integers(10,43)).tolist() for _ in range(4)]
        queries=[rng.integers(5,size=rng.integers(0,30)).tolist() for _ in range(4)]
        queries.extend([docs[0],docs[2][-15:]+docs[3][:20]])
        path=work/"fixture.u16"
        np.array([t for doc in docs for t in [256,*doc]],dtype="<u2").tofile(path)
        result=scan(exe,queries,path,work)
        for q,(best,_,_,c16,c32) in zip(queries,result):
            substrings={tuple(d[l:r+1]) for d in docs for l in range(len(d)) for r in range(l,len(d))}
            found=[(l,r) for l in range(len(q)) for r in range(l,len(q)) if tuple(q[l:r+1]) in substrings]
            assert best==max((r-l+1 for l,r in found),default=0)
            for k,count in [(16,c16),(32,c32)]:
                assert count==len({t for l,r in found if r-l+1>=k for t in range(l,r+1)})
    return 192


def main():
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--samples",action="store_true")
    a=cli.parse_args()
    corpus=ROOT/"train.u16"
    meta=json.loads((OUT/"corpus.json").read_text())
    assert checksum(corpus)==meta["train_sha256"]
    codec=Codec(json.loads((ROOT/"codec.json").read_text())["words"])
    if a.samples:
        texts=[r["text"] for r in json.loads((OUT/"test.json").read_text())["samples"]["radial"]]
        ids=[str(i) for i in range(len(texts))]
    else:
        texts=[r["text"] for r in json.loads((ROOT/"test.json").read_text())]
        ids=[key(t) for t in texts]
        assert ids==meta["panels"]["test"]
    queries=[codec.encode(t) for t in texts]
    stream=np.memmap(corpus,mode="r",dtype="<u2")
    tick=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);exe=work/"overlap"
        subprocess.run(["c++","-std=c++17","-O3","research/extended/overlap.cpp","-o",str(exe)],check=True)
        n=fixtures(exe,work)
        results=scan(exe,queries,corpus,work)
    records=[]
    for id_,q,(m,end,witness,c16,c32) in zip(ids,queries,results):
        if m:
            assert np.array_equal(q[end+1-m:end+1],stream[witness+1-m:witness+1])
        records.append(dict(id=id_,tokens=len(q),longest=m,end=end,train_end=witness,covered16=c16,covered32=c32))
    assert len(records)==len(texts)
    write(OUT/("sample-overlap.json" if a.samples else "overlap.json"),
          dict(source_sha256=checksum(Path("research/extended/overlap.cpp")),corpus_sha256=meta["train_sha256"],
               seconds=time.monotonic()-tick,fixture_queries=n,rows=records,
               fully_covered=sum(r["longest"]==r["tokens"] for r in records),
               below_half=sum(2*r["longest"]<r["tokens"] for r in records)))


if __name__=="__main__":
    main()
