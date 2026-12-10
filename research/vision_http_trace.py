"""Confirm that tracing a real local chat reply leaves every generated ID unchanged."""
import argparse
import json
from pathlib import Path

import requests
from research.vision_data import atom


def run(name):
    task=dict(messages=[dict(role="user",text="用英文翻译“海水”。只输出译文。")],max_tokens=18)
    data=[]
    for requested in (False,True):
        resp=requests.post("http://127.0.0.1:8182/v1/chat",json=dict(task,symbol_probabilities=requested),timeout=240)
        resp.raise_for_status()
        row=resp.json()
        row.pop("predicted_ink_png",None)
        data.append(row)
    left,right=data
    if (left["ids"],left["stop"],left["adapter_sha256"])!=(right["ids"],right["stop"],right["adapter_sha256"]):
        raise ValueError("Instrumented and ordinary generation differ")
    trace=right["symbol_probabilities"]
    if trace["status"]!="verified" or [r["token_id"] for r in trace["rows"]]!=left["ids"]:
        raise ValueError("Trace did not recover the emitted IDs")
    error=max(abs(r["token_probability"]-r["group_probability"]*r["slot_given_group"]) for r in trace["rows"])
    if error>2e-6:
        raise ValueError("Group/slot factorization drift")
    if name=="trained" and right["adapter_sha256"] is None:
        raise ValueError("Serving is still the original model")
    result=dict(input=task,ordinary=left,traced=right,maximum_probability_error=error)
    atom(Path("evidence/multimodal/http")/(name+"-trace.json"),result)
    print(json.dumps(dict(text=left["text"],n=len(left["ids"]),error=error,checkpoint=right["adapter_sha256"]),ensure_ascii=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("name",choices=["original","trained"])
    run(ap.parse_args().name)
