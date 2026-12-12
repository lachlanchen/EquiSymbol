"""One bounded serial GPU comparison. Resume only from the last saved optimizer."""
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file, load_file
from radial.symbol_budget import ARMS, BudgetLM, Config
from research.native_glyph_data import ASSETS, TEXT, read, put, sha
from research.vision_paths import gpu_lock

WORK = Path(".local/stream-v1/symbol")
PUB = Path("evidence/stream-v1/symbol")
B, T, N = 32, 256, 6144
SEEDS = (1249, 9371)
FILE = {"train": "b1564a4d469044c2b7b7359f7f52ccac1a38d5561963fd88db420ca0fee24e16",
        "dev": "1a40c6e87c8cf64f6643ecd86039a7ea8cf064cc77aad1b8afefad3a15b38ed8",
        "test": "024521969d779bc132323d0ec8472ac9546494d0206c903ee00d59f732c54ed6"}


def stream(split):
    a = np.load(TEXT/f"{split}_tokens.npy", mmap_mode="r")
    if hashlib.sha256(memoryview(a)).hexdigest() != FILE[split]:
        raise ValueError("Data drift")
    return a


def legend():
    assert sha(ASSETS/"alphabet.npy") == "c9d1601a2ac982f483f0ad1e4cb1373fd87b958bd745c1822933f9d2fb31e06c"
    assert sha(ASSETS/"tokenizer.json") == "d98595c6aef70d95f72748582fb9b4f53d76dd58c1ae1dd702ad7c84e1caf5e4"
    return torch.from_numpy(np.load(ASSETS/"alphabet.npy"))


def lr(step):
    return .0008*min(step/256, .55+.45*math.cos(math.pi*max(0, step-256)/(N-256)))


@torch.no_grad()
def evaluate(model, data, file=None):
    model.eval()
    # The very first symbol supplies context only. The final target is never padding.
    val = torch.from_numpy(np.array(data, dtype=np.int64)).cuda()
    x = torch.cat([val, val[:1]]).unfold(0, T+1, T)
    loss, right = [], []
    for block in x.split(8):
        scores = model.log_probs(block[:, :-1])
        loss.append(-scores.gather(-1, block[:, 1:, None]).squeeze(-1))
        right.append(scores.argmax(-1) == block[:, 1:])
    l = torch.cat(loss).flatten()[:-1].cpu().numpy()
    r = torch.cat(right).flatten()[:-1].cpu().numpy()
    assert len(l) == len(data)-1 and np.isfinite(l).all()
    if file is not None:
        np.savez_compressed(file, nll=l, exact=r)
    model.train()
    return dict(n=len(l), nats=float(l.mean(dtype=np.float64)), top1=int(r.sum()))


def run(arm, seed, train, indices, order_sha, dev):
    name = f"{arm}-{seed}"
    dest = WORK/name
    dest.mkdir(exist_ok=True)
    receipt, output = dest/"fit.json", dest/"weights.safetensors"
    backup = dest/"resume.pt"
    if receipt.exists():
        assert read(receipt)["weights"] == sha(output)
        return read(receipt)
    torch.manual_seed(seed)
    net = BudgetLM(arm, legend()).cuda()
    torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(net.parameters(), lr=lr(1), weight_decay=.1, betas=(.9, .95), fused=True)
    first, steps, prior = 0, [], 0.
    if backup.exists():
        r = torch.load(backup, weights_only=True, map_location="cpu")
        assert r["order"] == order_sha
        net.load_state_dict(r["state"])
        opt.load_state_dict(r["opt"])
        first, steps, prior = r["step"], r["steps"], r["wall"]
        del r
    print("fit", name, first, sum(x.numel() for x in net.parameters()), flush=True)
    torch.cuda.synchronize()
    start = base = time.monotonic()
    last = first
    totals = torch.zeros(2, device="cuda")
    pos = torch.arange(T+1, device="cuda")
    for step in range(first+1, N+1):
        row = train[indices[step-1, :, None] + pos].long()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = lr(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net(row[:, :-1], row[:, 1:])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        totals += torch.stack((loss.detach(), norm))
        if step in (32, 256) or step % 512 == 0:
            train_loss, grad = (totals/(step-last)).tolist()
            seconds = time.monotonic()-base
            if not math.isfinite(train_loss+grad) or torch.cuda.max_memory_allocated() > 12*2**30:
                raise RuntimeError((step, train_loss, grad))
            point = dict(step=step, train_nats=train_loss, grad_norm=grad,
                         seconds=seconds, targets=(step-last)*B*T, lr=lr(step))
            if step in (256, 1024, 3072, N):
                point["dev"] = evaluate(net, dev, dest/"dev.npz" if step == N else None)
            steps.append(point)
            print(name, step, f"{train_loss:.4f}", round(point["targets"]/seconds),
                  point.get("dev"), flush=True)
            if step % 2048 == 0 and step != N:
                torch.save(dict(state=net.state_dict(), opt=opt.state_dict(), step=step, steps=steps,
                                wall=prior+time.monotonic()-start, order=order_sha), dest/"resume.tmp")
                os.replace(dest/"resume.tmp", backup)
            totals.zero_()
            torch.cuda.synchronize()
            last, base = step, time.monotonic()
    save_file(net.state_dict(), str(output))
    result = dict(name=name, arm=arm, seed=seed, weights=sha(output), dev_scores=sha(dest/"dev.npz"),
                  order=order_sha, targets=N*B*T, steps=steps, peak_bytes=torch.cuda.max_memory_allocated(),
                  max_reserved=torch.cuda.max_memory_reserved(), wall=prior+time.monotonic()-start,
                  total_params=sum(x.numel() for x in net.parameters()),
                  trunk=sum(x.numel() for x in net.trunk.parameters())+net.pos.numel(),
                  train_seconds=sum(x["seconds"] for x in steps))
    assert sum(x["targets"] for x in steps) == N*B*T
    put(receipt, result)
    backup.unlink(missing_ok=True)
    return result


def main():
    WORK.mkdir(exist_ok=True, parents=True)
    if (PUB/"result.json").exists():
        raise RuntimeError("Finished")
    pins = {k: sha(k) for k in ("radial/block.py", "radial/symbol_budget.py",
            "research/train_symbol_budget.py", "evidence/stream-v1/symbol-plan.md")}
    if (WORK/"bindings.json").exists():
        assert read(WORK/"bindings.json") == pins
    put(WORK/"bindings.json", pins)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.5)
    start = time.monotonic()
    train = torch.from_numpy(np.array(stream("train"), dtype=np.int16)).cuda()
    dev = stream("dev")
    rows = []
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation((len(train)-1)//T)[:N*B].reshape(N, B)*T
        order_sha = hashlib.sha256(memoryview(np.ascontiguousarray(order))).hexdigest()
        indices = torch.from_numpy(order).cuda()
        for arm in (ARMS if seed == SEEDS[0] else reversed(ARMS)):
            if time.monotonic()-start > 14100:
                raise TimeoutError("Comparison ceiling")
            rows.append(run(arm, seed, train, indices, order_sha, dev))
            put(WORK/"progress.json", rows)
    test = stream("test")
    # Rank 263 is the one document straddling the two historical evaluation slices.
    assert sha(TEXT/"roster.jsonl") == "d31cc46673614e800b91729951d3299680a2a4c06571522ddd2dbb754090e28e"
    for row in rows:
        dest = WORK/row["name"]
        net = BudgetLM(row["arm"], legend())
        net.load_state_dict(load_file(str(dest/"weights.safetensors")))
        net.cuda()
        row["test"] = evaluate(net, test, dest/"test.npz")
        row["test_scores"] = sha(dest/"test.npz")
        with np.load(dest/"test.npz") as a:
            # Discard all blocks touching the shared document, including conditioning context.
            independent = a["nll"][1536:]
            row["no_bridge"] = dict(n=len(independent), nats=float(independent.mean(dtype=np.float64)),
                                    top1=int(a["exact"][1536:].sum()))
        del net
    put(PUB/"result.json", dict(bindings=pins, corpus=FILE, batch=B, length=T,
        steps=N, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        wall=time.monotonic()-start, rows=rows))
    print("finished", sha(PUB/"result.json"))


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Use physical GPU 0")
    with gpu_lock().open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
