"""Cross-check final model, raw test scores, probe grades and publication assets."""
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

from research.chat_assets import checksum
from research.extended.data import OUT
from research.extended.probes import cases
from research.story.train import write


def get(p):
    return json.loads(p.read_text())


def pair(a,b,sizes):
    diff=np.array(a)-np.array(b)
    sizes=np.asarray(sizes)
    # One draw at a time gives a separate implementation of the vectorized reducer.
    rng=np.random.default_rng(20261210)
    samples=[]
    for _ in range(10000):
        indices=rng.integers(len(sizes),size=len(sizes))
        samples.append(sum(diff[indices])/sum(sizes[indices]))
    return diff.sum()/sizes.sum(),np.quantile(samples,[.025,.975])


def main():
    data=get(OUT/"test.json"); scores=get(OUT/"result.json")
    other=get(OUT/"external.json"); cap=get(OUT/"capacity.json"); fit=get(OUT/"fit.json")
    corpus=get(OUT/"corpus.json")
    assert scores["test_sha256"]==other["primary_test"]==cap["primary_test_sha256"]==checksum(OUT/"test.json")
    assert len(set(corpus["panels"]["test"]))==data["n_stories"]==512
    prior=get(Path("evidence/story/corpus.json"))["panels"]
    assert not set(corpus["panels"]["test"]).intersection(prior["dev"]+prior["test"])
    manifest=get(Path("docs/model/release.json"))
    assert manifest==fit["releases"]["radial"]==get(OUT/"browser-parity.json")["model"]
    for file,pin in manifest["files"].items():
        assert checksum(Path("docs/model")/file)==pin
    assert get(OUT/"playground.json")["weights_sha256"]==manifest["files"]["story.safetensors"]
    export=get(Path("docs/comparison.json"))
    assert export["test_sha256"]==checksum(OUT/"test.json") and export["parameters"]==manifest["parameters"]
    for j,s in enumerate(export["samples"]):
        for a in ("radial","flat","qwen"):
            assert [s["prompt"],s["answers"][a]]==[data["samples"][a][j][k] for k in ("prompt","text")]
    n=data["n_stories"];w=data["n_wiki"]
    assert w==60 and len(data["bytes"])==2*n+w
    drift=[]
    for split,slice_,extra in [("stories",slice(0,n),slice(0,n)),("wiki",slice(2*n,2*n+w),slice(n,n+w))]:
        sizes=data["bytes"][slice_]
        rx=[r["bits"] for r in data["arms"]["radial"][slice_]]
        assert abs(sum(rx)/sum(sizes)-scores[split]["bits_per_byte"]["radial"])<1e-9
        for arm in ("flat","qwen","capacity","qwen_base","published_8m"):
            if arm in data["arms"]:
                bs=[r["bits"] for r in data["arms"][arm][slice_]]
                report=scores[split]["paired"][arm]; original=report["delta"]
            else:
                rows=cap if arm=="capacity" else other["checks"][arm]
                bs=[r["bits"] for r in rows["rows"][extra]]
                report=rows[split];original=report["radial_minus_external"]
            avg,ci=pair(rx,bs,sizes)
            drift.extend([abs(avg-original),*abs(ci-np.array(report["ci"]))])
    assert max(drift)<1e-9
    probe_rows=0
    assert cap["facts"]["probe_sha256"]==other["probe_sha256"]
    for arm,r in {**other["facts"],"capacity":cap["facts"]}.items():
        assert len(r["rows"])==48
        both=word=0
        for expected,observed in zip(cases(),r["rows"]):
            assert all(expected[k]==observed[k] for k in expected)
            results=[]
            for j,record in enumerate(observed["rows"]):
                assert (record["bits"][j]<record["bits"][1-j])==record["choice_correct"]
                ok=record["first_word"].casefold()==expected["answers"][j].casefold()
                assert ok==record["greedy_correct"]
                word+=ok;results.append(ok);probe_rows+=1
            both+=all(results)
        assert r["scores"]["all"]["greedy"]==dict(individual=word,both=both,first_miss=r["scores"]["all"]["greedy"]["first_miss"])
    assert probe_rows==576
    polys=get(OUT/"factors.json")
    assert polys["max_relabel_logp_error"]==0 and polys["test_sha256"]==scores["test_sha256"]
    overlap=get(OUT/"overlap.json")
    assert [r["id"] for r in overlap["rows"]]==corpus["panels"]["test"]
    assert all(0<=r["longest"]<=r["tokens"] for r in overlap["rows"])
    paths=[OUT/(k+".json") for k in ("corpus","fit","test","result","external","capacity-fit","capacity",
                "factors","overlap","sample-overlap","browser-parity","playground","lean")]
    paths += [Path("docs/comparison.json"),Path("docs/model/release.json"),Path("paper/equisymbol-stories.pdf")]
    write(OUT/"verification.json",dict(held_stories=n,articles=w,pairs_recounted=10,probe_answers=probe_rows,
          max_aggregate_drift=float(max(drift)),web_weights=manifest["files"]["story.safetensors"],
          bindings={p.as_posix():checksum(p) for p in paths}))


if __name__=="__main__":
    main()
