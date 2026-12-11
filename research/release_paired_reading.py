"""Activate a qualified residual and replay a real newly exact answer through the chat."""
import argparse
import base64
import fcntl
from pathlib import Path
import requests

from research.chat_assets import checksum
from research.vision_data import WORK, atom, digest
from research.vision_grounded_data import load
from research.vision_paired_data import MODEL, PRIVATE, PUBLIC, ROUTER
from research.vision_paths import gpu_lock

ACTIVE=Path("models/vision-chat/page-evidence.json")
PARENT=ACTIVE.with_name("adapter.safetensors")


def activate():
    with gpu_lock().open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        decision=load(PUBLIC/"decision.json")
        if not decision["accepted"] or not all(decision["gates"].values()):
            raise ValueError("Reading candidate did not meet its prospective release rule")
        freeze=load(PUBLIC/"freeze.json")
        if any(checksum(PUBLIC/(k+".json"))!=freeze[k] for k in ("gate","fit","reservation")):
            raise ValueError("Frozen preparation or weights changed")
        for p,k in ((PUBLIC/"freeze.json",decision["freeze"]),(ROUTER,load(PUBLIC/"gate.json")["weights"]),
                    (MODEL,load(ROUTER)["reading"]),(PARENT,load(PUBLIC/"fit.json")["bindings"]["parent"])):
            if checksum(p)!=k:
                raise ValueError("The serving configuration is no longer the assessed system")
        pin=dict(parent=checksum(PARENT),config=checksum(ROUTER),config_file=ROUTER.name,decision=checksum(PUBLIC/"decision.json"))
        if load(ACTIVE)!=pin:
            if checksum(ACTIVE)!=load(PUBLIC/"reservation.json")["previous"]:
                raise ValueError("The active serving model has moved")
            atom(ACTIVE,pin)


def live():
    d=load(PUBLIC/"decision.json")
    arms=d["rows"]
    # Prefer a gain in the content judgment, with a deterministic exact gain as fallback.
    changes=[(i,j) for i,(old,new) in enumerate(zip(arms["released"],arms["paired"]))
        for j,(a,b) in enumerate(zip(old["questions"],new["questions"])) if b.get("whole",0)>a.get("whole",0)]
    reason="first gained complete meaning"
    if not changes:
        changes=[(i,j) for i,(old,new) in enumerate(zip(arms["released"],arms["paired"]))
            for j,(a,b) in enumerate(zip(old["questions"],new["questions"])) if b["exact"]>a["exact"]]
        reason="first gained exact match"
    i,j=changes[0]
    r=load(PRIVATE/"test.json")[i]
    case=r["questions"][j]
    out=[]
    for q in (case,r["questions"][1-j]):
        idx=0 if q==r["questions"][0] else 1
        img=(WORK/"images"/r["image"]).read_bytes()
        assert digest(img)==r["image"]
        payload=dict(messages=[dict(role="user",text=q["prompt"],image=base64.b64encode(img).decode())],max_tokens=64,symbol_probabilities=True)
        req=requests.post("http://127.0.0.1:8182/v1/chat",json=payload,timeout=180)
        req.raise_for_status()
        rec=req.json()
        old,new=[load(PRIVATE/(arm+".json"))["answers"][i]["questions"][idx]["matched"] for arm in ("released","paired")]
        assert rec["ids"]==new["ids"] and rec["stop"]==new["stop"] and rec["evidence"]["bundle"]==checksum(ROUTER)
        assert rec["adapter_sha256"]==new["evidence"]["adapter"] and rec["symbol_probabilities"]["status"]=="verified"
        out.append(dict(id=q["id"],question=q["prompt"],gold=q["answers"],previous=old["text"],answer=rec["text"],
                   trace=len(rec["symbol_probabilities"]["rows"]),ids=rec["ids"],device=rec["device"],route=rec["evidence"],
                   stop=rec["stop"],ink=digest(base64.b64decode(rec["predicted_ink_png"]))))
    # Reuse the first generated answer as conversation history, with one original image.
    messages=[dict(role="user",text=out[0]["question"],image=base64.b64encode(img).decode()),
              dict(role="assistant",text=out[0]["answer"]),dict(role="user",text=out[1]["question"])]
    req=requests.post("http://127.0.0.1:8182/v1/chat",json=dict(messages=messages,max_tokens=64,symbol_probabilities=True),timeout=180)
    req.raise_for_status()
    follow=req.json()
    if follow["evidence"]["bundle"]!=checksum(ROUTER) or follow["symbol_probabilities"]["status"]!="verified":
        raise ValueError("Conversation used a different serving bundle or missing token trace")
    from research.vision_retention_data import comparison
    f1,exact=comparison(follow["text"],out[1]["gold"],"zh")
    continuation=dict(question=out[1]["question"],answer=follow["text"],ids=follow["ids"],stop=follow["stop"],
        exact=exact,f1=f1,device=follow["device"],route=follow["evidence"],ink=digest(base64.b64decode(follow["predicted_ink_png"])))
    atom(PUBLIC/"http.json",dict(selection=reason,decision=checksum(PUBLIC/"decision.json"),source=r["image"],
         outputs=out,second_turn=continuation))
    print([(r["question"],r["previous"],r["answer"]) for r in out])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("activate","live"))
    if parser.parse_args().action=="activate":
        activate()
    else:
        live()
