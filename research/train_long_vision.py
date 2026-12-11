"""One serial GPU owner with resumable optimizer, data cursor and native free validation."""
import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from radial.long_vision import LongVisionChat
from research.long_vision_data import DB, RUN, SEED, Stream, checksum, image, json_out
from research.vision_paths import gpu_lock

PARENT = Path("models/vision-chat/controls/natural-formation.safetensors")
PARENT_SHA = "71177464c94430609f673f3d8fa7f2677785545ad167c0896147f6c8088937d9"
BATCH = 4
MAX_STEPS = 320000
MAX_SECONDS = 7 * 24 * 3600
REST_INTERVAL = 160
EVAL_INTERVAL = 2000
HALT = False


def request_stop(*_):
    global HALT
    HALT = True


def snapshot(chat, optimizer, state):
    step = state["step"]
    directory = RUN / f"step-{step:08d}"
    tmp = RUN / f"step-{step:08d}.partial"
    tmp.mkdir(exist_ok=True)
    chat.save(tmp / "model.safetensors")
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    json_out(tmp / "state.json", dict(state, weights=checksum(tmp / "model.safetensors"),
                                      optimizer=checksum(tmp / "optimizer.pt")))
    if directory.exists():
        # Only possible when the app stops exactly at a completed checkpoint.
        if json.loads((directory / "state.json").read_text())["weights"] != checksum(tmp / "model.safetensors"):
            raise ValueError("Checkpoint step collision")
        shutil.rmtree(tmp)
    else:
        tmp.rename(directory)
    json_out(RUN / "latest.json", {"directory": directory.name, "step": step})
    best = json.loads((RUN / "best.json").read_text())["directory"] if (RUN / "best.json").exists() else None
    recent = sorted(p for p in RUN.glob("step-*") if p.is_dir() and not p.name.endswith(".partial"))
    for old in recent[:-2]:
        if old.name != best:
            shutil.rmtree(old)
    return directory


@torch.inference_mode()
def validate(chat, step):
    from difflib import SequenceMatcher
    panel = json.loads((RUN / "development.json").read_text())
    totals = defaultdict(list)
    answers = []
    for r in panel:
        task = r["task"]
        pic = image(r)
        value = chat.loss(r["prompt"], pic, r["answer"])
        if value is None:
            raise RuntimeError("Development example too long")
        loss, tokens = value
        if len(totals[task]) < 3:
            reply = chat.answer(r["prompt"], pic, 96)
            answers.append(dict(group=r["group"], task=task, text=reply["text"], stop=reply["stop"],
                                exact=reply["text"].strip()==r["answer"].strip(),
                                character_similarity=SequenceMatcher(None, reply["text"], r["answer"], autojunk=False).ratio()))
        totals[task].append((float(loss), tokens))
    means = {task: sum(a*b for a,b in rows)/sum(b for _,b in rows) for task,rows in totals.items()}
    result = dict(step=step, cross_entropy_nats=means, equal_task_mean=sum(v for k,v in means.items() if k != "formation")/(len(means)-1),
                  panel_size=len(panel), answers=answers)
    json_out(RUN / f"dev-{step:08d}.json", result)
    return result


def train(gpu, edition_clauses=False):
    from radial.vision_batch import example, backward_group
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device = "cuda:0"  # Launcher binds one physical UUID before torch import.
    data = json.loads((RUN / "data.json").read_text())
    if checksum(DB) != data["database"] or checksum(RUN / "development.json") != data["development"]:
        raise ValueError("Data hash mismatch")
    if checksum(PARENT) != PARENT_SHA:
        raise ValueError("Parent weights differ")
    pins = {str(p):checksum(p) for p in [Path(__file__), Path("radial/long_vision.py"),
            Path("research/long_vision_data.py"), Path("radial/vision_batch.py"),
            Path("radial/vision_chat.py"), RUN / "data.json", PARENT,
            Path(".local/multimodal/base/model.safetensors"), Path("models/vision-chat/alphabet.npz")]}
    if edition_clauses:
        from research.formation_clauses import DIR, evaluate
        from research.long_vision_curriculum import EditionStream, compatible_prior
        for path in [DIR/"seal.json", Path("research/formation_clauses.py"), Path("research/long_vision_curriculum.py")]:
            pins[str(path)] = checksum(path)
    latest = RUN / "latest.json"
    state = dict(step=0, cursor=0, targets=0, active_seconds=0., domains={}, skipped=0)
    checkpoint = None
    if latest.exists():
        checkpoint = RUN / json.loads(latest.read_text())["directory"]
        state = json.loads((checkpoint / "state.json").read_text())
        if state["pins"] != pins:
            if not edition_clauses or not compatible_prior(state["pins"], pins, Path(__file__)):
                raise RuntimeError("Resume inputs changed")
            state["curriculum_parent"] = checksum(checkpoint/"state.json")
            state["edition_start"] = max(2000, state["step"])
            json_out(RUN/"curriculum-handoff.json", dict(step=state["step"], cursor=state["cursor"],
                     parent_state=state["curriculum_parent"], parent_optimizer=state["optimizer"],
                     start=state["edition_start"], old_pins=state["pins"], new_pins=pins))
        if any(checksum(checkpoint/f)!=state[k] for f,k in [("model.safetensors","weights"),("optimizer.pt","optimizer")]):
            raise RuntimeError("Incomplete checkpoint")
    state["pins"] = pins
    chat = LongVisionChat(device, PARENT, checkpoint/"model.safetensors" if checkpoint else None)
    params = list(chat.trainable().values())
    opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=.01, fused=True)
    if checkpoint:
        opt.load_state_dict(torch.load(checkpoint/"optimizer.pt", map_location=device, weights_only=True))
    stream = Stream()
    if edition_clauses:
        start = state.setdefault("edition_start", 2000)
        stream = EditionStream(stream, max(start*BATCH, state["cursor"]) if state["step"]==start else start*BATCH)
    counts = Counter(state["domains"])
    receipt = dict(gpu=gpu, pid=os.getpid(), resumed_step=state["step"], trainable=sum(p.numel() for p in params),
                   total=sum(p.numel() for p in chat.model.parameters()), time=time.time(), max_steps=MAX_STEPS,
                   max_active_seconds=MAX_SECONDS, batch=BATCH)
    json_out(RUN/"owner.json", receipt)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_stop)
    base_time = state["active_seconds"]
    started = time.monotonic()

    def assess():
        step = state["step"]
        path = RUN / f"dev-{step:08d}.json"
        report = json.loads(path.read_text()) if path.exists() else validate(chat, step)
        bestfile = RUN / "best.json"
        best = json.loads(bestfile.read_text()) if bestfile.exists() else None
        if best is None or report["equal_task_mean"] < best["loss"]:
            json_out(bestfile, dict(step=step, directory=f"step-{step:08d}", loss=report["equal_task_mean"]))
        print("evaluated", step, report["cross_entropy_nats"], flush=True)

    if not checkpoint:
        snapshot(chat, opt, state)
    if state["step"] in (0,64) or state["step"] % EVAL_INTERVAL == 0:
        assess()
    if edition_clauses and state["step"]==start and not (DIR/f"dev-{start:08d}.json").is_file():
        evaluate(chat,start)
    while state["step"] < MAX_STEPS and state["active_seconds"] < MAX_SECONDS and not HALT:
        step = state["step"]+1
        progress = min(1., max((step-256)/(MAX_STEPS-256), state["active_seconds"]/MAX_SECONDS))
        lr = 3e-5 * min(1., step/128) * (.2 + .8*(1+math.cos(math.pi*progress))/2)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss, n, tokens = 0., 0, 0
        while n < BATCH:
            row, domain = stream.get(state["cursor"])
            state["cursor"] += 1
            item = example(chat, row["prompt"], image(row), row["answer"])
            if item is None:
                state["skipped"] += 1
                continue
            loss += backward_group(chat, [item])
            n += 1
            tokens += item.target.numel()
            counts[domain] += 1
        for p in params:
            if p.grad is not None:
                p.grad.div_(n)
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        state.update(step=step, targets=state["targets"]+tokens, domains=dict(counts),
                     active_seconds=base_time + time.monotonic()-started)
        if step in (1,8,32) or step%16==0:
            record=dict(step=step, cursor=state["cursor"], supervised_tokens=state["targets"], loss=loss/n,
                        gradient_norm=float(norm), lr=lr, seconds=state["active_seconds"], time=time.time(),
                        peak_allocated=torch.cuda.max_memory_allocated(), domains=dict(counts))
            json_out(RUN/"progress.json", record)
            with (RUN/"training.jsonl").open("a") as out:
                print(json.dumps(record), file=out)
            print("training",step,state["cursor"],state["targets"],round(loss/n,4),flush=True)
        end = step==MAX_STEPS or state["active_seconds"]>=MAX_SECONDS
        clause_review = edition_clauses and (step in (start, start+1000) or (step>start and step%10000==0))
        if clause_review or step in (16,64) or step%REST_INTERVAL==0 or step%EVAL_INTERVAL==0 or HALT or end:
            snapshot(chat,opt,state)
        if step==64 or step%EVAL_INTERVAL==0 or end:
            assess()
        if clause_review:
            evaluate(chat,step)
    json_out(RUN / "exit.json", dict(step=state["step"], stopped_by_signal=HALT,
                                     complete=not HALT, targets=state["targets"], time=time.time()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--edition-clauses", action="store_true")
    args=parser.parse_args()
    lock=gpu_lock().with_name(f"ilm_gpu{args.gpu}.lock")
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.gpu,args.edition_clauses)


if __name__ == "__main__":
    main()
