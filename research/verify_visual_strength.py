"""Independently read native token IDs, original publisher answers and paired intervals."""
import gzip
import json
import re
import string
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from radial.visual_strength import GATE, PictureGate
from research.public_qa_data import RAW, sha, write
from research.table_reasoning import pictured
from research.table_reasoning_data import ROOT as TABLE
from research.verify_vision_bridge import original_time_answers
from research.vision_bridge_data import cohort, read
from research.vision_paths import raw_root
from research.visual_strength_data import MID, OUT, sources


def normalize(text):
    translation = str.maketrans("", "", string.punctuation)
    return " ".join(re.sub(r"\b(the|an|a)\b", " ", text.lower().translate(translation)).split())


def original_spans(path, prefix=""):
    return {prefix+q["id"]:[a["text"] for a in q["answers"] if a["text"] in para["context"]]
            for doc in read(path)["data"] for para in doc["paragraphs"] for q in para["qas"]}


def main():
    result, fit = read(OUT/"result.json"), read(OUT/"fit.json")
    tokenizer = AutoTokenizer.from_pretrained(".local/multimodal/base", local_files_only=True)
    eos = set(read(Path(".local/multimodal/base/generation_config.json"))["eos_token_id"])
    verified, lengths = {}, {}
    full_wins = half_wins = 0
    intervals = 0
    for split, math_source, passage_split in (("calibration","train.json","train"),("held","test1k.json","dev")):
        groups = sources(split)
        record = read(OUT/(split+"-freeze.json"))
        assert sha(OUT/"sources.json") == record["sources"]
        assert sha(OUT/(split+"-freeze.json")) == (fit["calibration"] if split=="calibration" else result["freeze"])
        gold_math = read(TABLE/math_source)
        gold_reading = original_spans(raw_root()/"cmrc2018"/("cmrc2018_"+passage_split+".json"))
        xquad = original_spans(RAW/"xquad.zh.json", "xquad/")
        old = cohort("bus-fit") if split == "calibration" else read(TABLE/"test-bus.json")+cohort("bus")+read(MID/"bus.json")
        times = original_time_answers(groups["bus"],old)
        outcomes, native = {}, {}
        verified[split] = 0
        lengths[split] = {}
        for arm,meta in record["arms"].items():
            path = OUT/(split+"-"+arm+".json.gz")
            assert sha(path) == meta["sha256"]
            response = json.loads(gzip.decompress(path.read_bytes()))
            outcomes[arm] = {}
            native[arm] = response
            lengths[split][arm] = {}
            for task, cases in groups.items():
                flags = []
                emitted = capped = 0
                for row,episode in zip(cases,response[task],strict=True):
                    assert len(episode) == (2 if task=="bus" else 1)
                    correct = []
                    for turn,out in enumerate(episode):
                        assert out["id"]==row["id"] and sha(TABLE/"pages"/(row["page"]+".png"))==out["page"]
                        ids = out["ids"]
                        text = tokenizer.decode(ids,skip_special_tokens=True).strip()
                        assert out["reply"]==text and not eos.intersection(ids[:-1])
                        ended = ids[-1] in eos
                        assert ("eos" if ended else "cap")==out["stop"]
                        assert ended or len(ids)==(64 if task in ("reading","xquad") else 512)
                        if task=="math":
                            numbers=re.findall(r"-?[0-9]+(?:\.[0-9]+)?",text.replace(",",""))
                            gold=gold_math[row["id"]]["answer"].replace(",","")
                            ok=bool(numbers and Decimal(numbers[-1])==Decimal(gold))
                        elif task=="bus":
                            printed=list(dict.fromkeys(re.findall(r"(?<!\d)\d{1,2}:\d\d(?!\d)",text.replace("：",":"))))
                            ok=printed==times[row["id"],turn]
                        else:
                            gold=(gold_reading if task=="reading" else xquad)[row["id"]]
                            ok=any(normalize(text)==normalize(answer) for answer in gold)
                        correct.append(ended and ok)
                        verified[split]+=1
                        emitted+=len(ids)
                        capped+=int(not ended)
                    flags.append(all(correct))
                outcomes[arm][task] = flags
                lengths[split][arm][task] = dict(tokens=emitted,capped=capped)
        for task,cases in groups.items():
            if split=="calibration":
                for i,(r,vote) in enumerate(zip(cases,fit["records"][task],strict=True)):
                    a,b = outcomes["bridge"][task][i], outcomes["midpoint"][task][i]
                    assert vote==dict(id=r["id"],page=r["page"],full=a,half=b)
                    full_wins+=int(a and not b)
                    half_wins+=int(b and not a)
                continue
            for i,c in enumerate(cases):
                chosen="bridge" if record["strengths"][c["page"]]==1 else "midpoint"
                assert native["adaptive"][task][i] == native[chosen][task][i]
            for arm in outcomes:
                assert outcomes[arm][task] == result["hits"][arm][task]
                assert sum(outcomes[arm][task])==result["correct"][arm][task]
                if arm=="adaptive":
                    continue
                dif = np.subtract(np.asarray(outcomes["adaptive"][task],int),outcomes[arm][task])
                draws = np.random.default_rng(20261211).choice(dif, size=(10000,len(dif)),replace=True)
                comp = result["comparisons"][task][arm]
                assert np.allclose(np.quantile(draws.mean(axis=1),[.025,.975]),comp["ci95"],rtol=0,atol=1e-15)
                assert int((dif>0).sum())==comp["gains"] and int((dif<0).sum())==comp["losses"]
                intervals+=1
    assert (full_wins,half_wins)==(fit["full_wins"],fit["half_wins"])
    assert sha(GATE)==fit["gate"]
    # Time feature calculation and decision on decoded, resident images on one CPU.
    gate = PictureGate()
    pictures = [pictured(r["page"]) for v in groups.values() for r in v]
    passes=[]
    for _ in range(5):
        start=time.perf_counter()
        choices=[gate.choose([p]) for p in pictures]
        passes.append(time.perf_counter()-start)
    assert choices==[record["strengths"][r["page"]] for v in groups.values() for r in v]
    write(OUT/"audit.json",dict(result=sha(OUT/"result.json"),fit=sha(OUT/"fit.json"),
          source=sha(__file__),verified_replies=verified, intervals=intervals, tokens=lengths,
          matched_native_episodes=len(pictures),gate_bytes=GATE.stat().st_size,
          origin="decoded resident PIL images",gate_seconds_per_panel=passes))


if __name__=="__main__":
    main()
