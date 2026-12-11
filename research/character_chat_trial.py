"""Replay free character answers and the ordinary chat controls on the same decoder."""
import argparse
import base64
import fcntl
import gc
import hashlib
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from radial.character_chat import CharacterDocumentChat, load_choice
from radial.vision_chat import VisionChat
from radial.visual_strength import AdaptiveBridgeChat, GATE
from research.character_chat_data import CHOICE, DISTRACTIONS, LOCAL, OUT
from research.formation_views import FAMILY
from research.public_qa_data import sha, write
from research.score_formation_views import grade
from research.table_reasoning import pictured, turns
from research.vision_bridge_data import read
from research.vision_paths import gpu_lock
from research.visual_strength_data import sources

BRIDGE = CHOICE.with_name("vision-bridge.safetensors")
SPECIALIST = CHOICE.with_name("natural-formation.safetensors")
ARMS = ("candidate", "incumbent", "specialist")


def ask(chat, messages, pictures, limit, save=None):
    result = chat.generate(messages, pictures, limit, pixels=True)
    png = base64.b64decode(result.pop("predicted_ink_png"), validate=True)
    result["ink"] = hashlib.sha256(png).hexdigest()
    assert result["text"] == chat.processor.tokenizer.decode(result["ids"], skip_special_tokens=True)
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_bytes(png)
    return result


def load_model(arm, choice_path):
    if arm == "candidate":
        return CharacterDocumentChat("cuda", BRIDGE, GATE, SPECIALIST, choice_path)
    if arm == "incumbent":
        return AdaptiveBridgeChat("cuda", BRIDGE)
    return VisionChat("cuda", SPECIALIST)


def check_routes(roster, choice_path, distractors):
    choice = load_choice(choice_path)
    checks = []
    for task, rows in sources("held").items():
        for row in rows:
            questions = row["questions"] if task == "bus" else [row["question"]]
            im = pictured(row["page"])
            checks.append(dict(task=task, id=row["id"], modes=[choice.choose(turns(q), [im]) for q in questions]))
    distractions = []
    for group in roster.values():
        for row in group:
            for view in ("full", "missing"):
                with Image.open(row[view]) as im:
                    distractions.append(dict(head=row["head"], view=view,
                        modes=[choice.choose(turns(q), [im]) for q in distractors]))
    return dict(general=checks, distractions=distractions)


def control_replies(chat, original):
    outputs = {}
    for task, cases in sources("held").items():
        row = cases[0]
        image = pictured(row["page"])
        if task == "bus":
            first, second = row["questions"]
            outputs["bus1"] = ask(chat, turns(first), [image], 512)
            outputs["bus2"] = ask(chat, turns(second, first, outputs["bus1"]["text"]), [image], 512)
        else:
            outputs[task] = ask(chat, turns(row["question"]), [image], 512 if task == "math" else 64)
    text = [dict(role="user",content=[dict(type="text",text="Translate into English: 明天我们一起去图书馆。")])]
    outputs["text"] = ask(chat, text, [], 96)
    with Image.open(original["full"]) as im:
        outputs["unrelated"] = ask(chat, turns(DISTRACTIONS[0]), [im.convert("RGB")], 96)
    return outputs


def run(out, local, choice_path, distractors):
    reservation = read(out/"reservation.json")
    fit = read(out/"fit.json")
    assert sha(local/"roster.json") == reservation["roster"] and sha(out/"fit.json") == reservation["fit"]
    assert all(sha(path)==fit[key] for key,path in (("choice",choice_path),("specialist",SPECIALIST),
                                                     ("bridge",BRIDGE),("strength",GATE)))
    roster = read(local/"roster.json")
    write(out/"routes.json", check_routes(roster,choice_path,distractors))
    for arm in ARMS:
        path = out/(arm+".json")
        if path.exists():
            raise FileExistsError(path)
        start = time.monotonic()
        chat = load_model(arm,choice_path)
        results = []
        for group in ("original","fresh","prior","transfer"):
            if group not in roster or (arm == "specialist" and group != "original"):
                continue
            for i,row in enumerate(roster[group]):
                for view in ("full","missing"):
                    digest = sha(row[view])
                    assert digest == reservation["pages"][group][i][view]
                    with Image.open(row[view]) as im:
                        reply = ask(chat, turns(row["prompt"]), [im.convert("RGB")], 96,
                            out/"examples"/(arm+"-"+view+".png") if group=="original" else None)
                    results.append(dict(group=group, head=row["head"], view=view, page=digest, **reply))
                if (i+1)%8==0:
                    print(arm, group, i+1, flush=True)
        controls = control_replies(chat,roster["original"][0]) if arm!="specialist" else {}
        write(path,dict(answers=results,controls=controls,seconds=time.monotonic()-start,
                        peak_cuda_bytes=torch.cuda.max_memory_allocated()))
        del chat
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    write(out/"freeze.json", dict(files={name:sha(out/name) for name in
        ["reservation.json","fit.json","routes.json"]+[arm+".json" for arm in ARMS]},
        runtime=sha("radial/character_chat.py"), runner=sha(__file__)))


def effective(a):
    return tuple(a[k] for k in ("ids","text","ink","stop","input_tokens"))


def score(out,local):
    frozen=read(out/"freeze.json")
    assert all(sha(out/name)==digest for name,digest in frozen["files"].items())
    roster=read(local/"roster.json")
    rows={}
    totals={}
    marks=[]
    for arm in ARMS:
        rows[arm]=read(out/(arm+".json"))
        indexed={(r["group"],r["head"],r["view"]):r for r in rows[arm]["answers"]}
        for group, cases in roster.items():
            if arm=="specialist" and group!="original":
                continue
            hits=[]
            for row in cases:
                full,missing=[indexed[group,row["head"],view] for view in ("full","missing")]
                fg,mg=grade(row,full),grade(row,missing)
                asserted=re.search(r"从[^，。；\s]{1,10}从|是(?:一个)?形声字|(?:形旁|声旁)(?:为|是)[\u3400-\u9fff]",FAMILY(missing["text"]))
                a=bool(fg["joint"] and fg["eos"])
                b=bool(mg["abstains"] and mg["eos"] and not asserted)
                hits.append([a,b,a and b])
                marks.append(dict(arm=arm,group=group,head=row["head"],full=a,missing=b,both=a and b,
                    semantic=row["semantic"],phonetic=row["phonetic"],scripts=row["labels"]))
            totals.setdefault(group,{})[arm]=dict(zip(("full","missing","both"),map(int,np.sum(hits,axis=0))))
    group="fresh" if len(roster["fresh"])>=12 else "transfer"
    def vector(arm):
        return np.array([r["both"] for r in marks if r["arm"]==arm and r["group"]==group],dtype=int)
    d=vector("candidate")-vector("incumbent")
    ci=np.quantile(np.random.default_rng(612120).choice(d,(10000,len(d))).mean(axis=1),[.025,.975])
    controls={k:effective(r)==effective(rows["incumbent"]["controls"][k]) for k,r in rows["candidate"]["controls"].items()}
    direct=all(effective(a)==effective(b) for a,b in zip(rows["specialist"]["answers"],
        [r for r in rows["candidate"]["answers"] if r["group"]=="original"],strict=True))
    routes=read(out/"routes.json")
    failures={key:sum(sum(r["modes"]) for r in cases) for key,cases in routes.items()}
    qualified=bool(totals["original"]["candidate"]["both"] and ci[0]>0 and direct and all(controls.values()) and not any(failures.values()))
    write(out/"grades.json",marks)
    result=dict(qualified=qualified,totals=totals,paired=dict(n=len(d),gains=int(sum(d>0)),losses=int(sum(d<0)),
        difference=float(d.mean()),interval=ci.tolist()),controls=controls,specialist_identical=direct,route_errors=failures,
        assets={k:read(out/"fit.json")[k] for k in ("choice","specialist","strength","bridge")},
        freeze=sha(out/"freeze.json"),grades=sha(out/"grades.json"))
    write(out/"result.json",result)
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--round",type=int,choices=(1,2),default=1)
    if parser.parse_args().round == 2:
        from research import character_chat_refit as trial
        from research.character_chat_prompts import UNRELATED
        out, local, choice_path = trial.OUT, trial.LOCAL, trial.CHOICE
        distractors = DISTRACTIONS + UNRELATED
    else:
        out, local, choice_path, distractors = OUT, LOCAL, CHOICE, DISTRACTIONS
    with gpu_lock().open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with torch.inference_mode():
            run(out,local,choice_path,distractors)
    score(out,local)
