"""One-pass single-GPU adaptation on paired authentic pictured questions."""
import fcntl
import time
from pathlib import Path

import torch
from radial.vision_batch import backward_batch
from radial.vision_chat import PROMOTED, VisionChat
from research.chat_assets import checksum
from research.train_vision_chat import load_image
from research.vision_data import WORK, atom, rank
from research.vision_energy import cumulative, snapshot
from research.vision_grounded_data import load
from research.vision_paired_data import MODEL, PRIVATE, PUBLIC
from research.vision_paths import gpu_lock


def fit():
    reserve = load(PUBLIC / "reservation.json")
    parent = load(Path("models/vision-chat/page-evidence.json"))
    train_file = PRIVATE / "train.json"
    if checksum(train_file) != reserve["files"]["train"] or checksum(PROMOTED) != parent["parent"]:
        raise ValueError("Changed training projection or base residual")
    source = load(train_file)
    for article in source:
        if checksum(WORK / "images" / article["image"]) != article["image"]:
            raise ValueError("Changed article pixels")
    examples = sorted((dict(prompt=q["prompt"], image=r["image"], answer=q["answers"][0], id=q["id"])
                       for r in source for q in r["questions"]), key=lambda r: rank("paired-reading/order/"+r["id"]))
    bind = dict(reservation=checksum(PUBLIC/"reservation.json"), parent=parent["parent"],
                batch=checksum(Path("radial/vision_batch.py")), training=checksum(Path(__file__)))
    state = PRIVATE / "optimizer.pt"
    torch.manual_seed(20261224)
    chat = VisionChat("cuda", PROMOTED)
    params = chat.trainable()
    opt = torch.optim.AdamW(params.values(), lr=4e-5, weight_decay=.01)
    steps = targets = position = 0
    elapsed = 0.
    energy = 0
    if state.exists():
        saved = torch.load(state, weights_only=True, map_location="cpu")
        if saved["bindings"] != bind:
            raise ValueError("Checkpoint belongs to a different fit")
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(saved["weights"][k])
        opt.load_state_dict(saved["optimizer"])
        position,steps,targets,elapsed,energy = (saved[k] for k in ("rows","steps","targets","seconds","millijoules"))
        del saved
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    board = snapshot()
    while position < len(examples):
        batch = examples[position:position+4]
        opt.zero_grad(set_to_none=True)
        _, used, supervised = backward_batch(chat,batch,load_image)
        if used != len(batch):
            raise ValueError("A reserved training question exceeded the context allowance")
        for p in params.values():
            if p.grad is not None:
                p.grad.div_(used)
        torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 4e-5 * min((steps+1)/32,1.)
        opt.step()
        position += used
        targets += supervised
        steps += 1
        if steps % 100 == 0 or position == len(examples):
            progress = dict(steps=steps,rows=position,targets=targets,seconds=elapsed+time.monotonic()-start,
                            millijoules=cumulative(energy,board))
            temp = state.with_suffix(".tmp")
            torch.save(dict(**progress,bindings=bind,optimizer=opt.state_dict(),
                       weights={k:p.detach().cpu() for k,p in params.items()}),temp)
            temp.replace(state)
            atom(PRIVATE/"progress.json",progress)
            print(f"{position}/{len(examples)} presentations, {steps} updates",flush=True)
    chat.save(MODEL)
    atom(PUBLIC/"fit.json",dict(**progress,bindings=bind,candidate=checksum(MODEL),gpu=torch.cuda.get_device_name(),
         peak_allocation=torch.cuda.max_memory_allocated(),trainable=sum(p.numel() for p in params.values()),
         families=len(source),final=True))


if __name__ == "__main__":
    with gpu_lock().open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if torch.cuda.device_count()!=1:
            raise RuntimeError("Exactly one visible card is required")
        torch.set_num_threads(2)
        if not (PUBLIC/"fit.json").exists():
            fit()
