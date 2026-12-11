"""Time grouped conventional attention adaptation on the same 32 training examples."""
import fcntl
import json
from pathlib import Path
from statistics import median
import time

import torch
from torch.nn import functional as F

from radial.vision_batch import example, subgroups
from research.chat_assets import checksum
from research.train_vision_chat import PUBLIC, load_image, records
from research.vision_attention_control import AttentionControl
from research.vision_data import WORK, atom
from research.vision_paths import gpu_lock


def conventional_batch(chat, rows):
    examples = [example(chat, r["prompt"], load_image(r), r["answer"]) for r in rows]
    if any(item is None for item in examples):
        raise RuntimeError("A registered training example was skipped")
    losses = []
    for group in subgroups(examples):
        histories = [item.history for item in group]
        pad = chat.processor.tokenizer.pad_token_id
        ids = torch.nn.utils.rnn.pad_sequence(histories, batch_first=True, padding_value=pad)
        lengths = torch.tensor([item.length for item in group], device=ids.device)
        mask = torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths[:, None]
        inputs = dict(input_ids=ids, attention_mask=mask.long(), use_cache=False)
        for key in ("pixel_values", "image_grid_thw"):
            parts = [item.inputs[key] for item in group if key in item.inputs]
            if parts:
                inputs[key] = torch.cat(parts)
        hidden = chat.model.model(**inputs).last_hidden_state
        targets = [item.target for item in group]
        selected = torch.cat([hidden[i, item.first:item.first+t.numel()]
                              for i, (item, t) in enumerate(zip(group, targets))])
        logits = chat.model.lm_head(selected).float()
        costs = F.cross_entropy(logits, torch.cat(targets), reduction="none")
        loss = sum(part.mean() for part in costs.split([t.numel() for t in targets]))
        loss.backward()
        losses.append(float(loss.detach()))
    return sum(losses), sum(item.target.numel() for item in examples)


def conventional_serial(chat, rows):
    loss_sum = 0.
    tokens = 0
    for row in rows:
        loss, count = chat.loss(row["prompt"], load_image(row), row["answer"])
        loss.backward()
        loss_sum += float(loss.detach())
        tokens += count
    return loss_sum, tokens


def main():
    out = PUBLIC / "batched/attention-timing.json"
    if out.exists():
        return
    torch.set_num_threads(2)
    weights = WORK / "attention-control/attention.safetensors"
    receipt = PUBLIC / "attention-control/result.json"
    baseline = json.loads(receipt.read_text())
    probe = PUBLIC / "batched/preflight.json"
    optical = json.loads(probe.read_text())
    if checksum(weights) != baseline["weights"]:
        raise ValueError("Conventional weights changed")
    train = WORK / "train.jsonl"
    if checksum(train) != optical["bindings"]["training"]:
        raise ValueError("Training roster changed")
    rows = records(train)
    chat = AttentionControl("cuda")
    chat.restore(weights)
    checks = []
    for i, expected in enumerate(optical["rows"]):
        group = rows[4*i:4*i+4]
        if [r["group"] for r in group] != expected["groups"]:
            raise ValueError("Timing groups differ")
        times = {"serial": [], "batched": []}
        costs, grads = {}, {}
        for rep in range(4):
            order = ("serial","batched") if rep % 2 == 0 else ("batched","serial")
            for mode in order:
                chat.model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                start = time.perf_counter()
                func = conventional_batch if mode == "batched" else conventional_serial
                cost, targets = func(chat, group)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                if targets != expected["targets"]:
                    raise ValueError("Different number of supervised tokens")
                if rep:
                    times[mode].append(elapsed)
                else:
                    costs[mode] = cost / len(group)
                    grads[mode] = torch.cat([p.grad.flatten().detach().cpu().double()
                                             for p in chat.trainable().values()])
        a, b = grads["serial"], grads["batched"]
        checks.append(dict(groups=expected["groups"], targets=targets, objective=costs,
                           cosine=float((a@b)/(a.norm()*b.norm())), seconds=times))
    def total(records, mode, rep):
        return sum(row["seconds"][mode][rep] for row in records)
    def ratio(left, mode, right, other):
        return median(total(left, mode, j)/total(right, other, j) for j in range(3))
    atom(out, dict(weights=checksum(weights), conventional_receipt=checksum(receipt),
                   optical_receipt=checksum(probe), implementation=checksum(Path(__file__)),
                   device=torch.cuda.get_device_name(), rows=checks,
                   conventional_serial_over_batched=ratio(checks,"serial",checks,"batched"),
                   batched_optical_over_conventional=ratio(optical["rows"],"batched",checks,"batched")))


if __name__ == "__main__":
    with gpu_lock().open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
