"""Synchronous two-device adaptation; one optimizer owns the terminal weights."""

import argparse
import fcntl
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch
from PIL import Image

from radial.vision_batch import backward_batch
from radial.vision_chat import PROMOTED, VisionChat
from radial.vision_evidence_serving import configuration, restore
from research.chat_assets import checksum
from research.formation_views import DATA, REPORT, WEIGHT, QUESTION
from research.historical_bilingual import FOLDER, WEIGHTS as PARENT, read
from research.vision_data import atom
from research.vision_paths import gpu_lock, ilm_root


def image(row):
    with Image.open(row["path"]) as src:
        return src.convert("RGB")


def flat(params, grad=False):
    return torch.cat([(p.grad if grad else p.detach()).reshape(-1) for p in params])


def board_energy(i):
    import json

    try:
        p = subprocess.run(
            [
                "with-current-nvidia",
                sys.executable,
                "-m",
                "scripts.measure_writer_energy",
                "--gpu",
                str(i),
            ],
            cwd=ilm_root(),
            capture_output=True,
            check=True,
            timeout=10,
            text=True,
        )
        row = json.loads(p.stdout)
        if row["uuid"] == os.environ["CUDA_VISIBLE_DEVICES"].split(",")[i]:
            return row["millijoules"]
    except (ValueError, KeyError, OSError, subprocess.SubprocessError):
        pass
    return None


def fit(repeated=False):
    weight = (
        WEIGHT.with_name("formation-full-repeat.safetensors") if repeated else WEIGHT
    )
    train_registered(
        DATA,
        REPORT,
        PARENT,
        weight,
        read(REPORT.parent / "bilingual/fit.json")["weights"],
        repeated,
    )


def train_registered(data, report, parent, weight, parent_digest, repeated=False):
    registration = read(report / "reservation.json")
    if (
        checksum(data / "train.json") != registration["train"]
        or checksum(parent) != parent_digest
    ):
        raise ValueError("Training data or parent changed")
    receipt_path = report / ("repeat-fit.json" if repeated else "fit.json")
    if weight.exists() or receipt_path.exists():
        raise FileExistsError("Terminal adapter already exists")
    rows = read(data / "train.json")
    if repeated:
        full = {r["head"]: r["path"] for r in rows if r["source"] == "desk-full"}
        replaced = 0
        for r in rows:
            if r["source"] == "desk-focused":
                replaced += r["path"] != full[r["head"]]
                r["path"] = full[r["head"]]
        if replaced != 951:
            raise ValueError("Source-view substitution changed")
    start = time.monotonic()
    counters = [board_energy(i) for i in range(2)]
    models = [VisionChat("cuda:" + str(i), parent) for i in range(2)]
    names = list(models[0].trainable())
    params = [list(net.trainable().values()) for net in models]
    if names != list(models[1].trainable()) or not torch.equal(
        flat(params[0]).cpu(), flat(params[1]).cpu()
    ):
        raise ValueError("Replica initialization differs")
    opt = torch.optim.AdamW(params[0], lr=4e-5, weight_decay=0.01)
    tokens = 0
    examples = [0, 0]

    def backward(i, batch):
        torch.cuda.set_device(i)
        models[i].model.zero_grad(set_to_none=True)
        return backward_batch(models[i], batch, image)

    with ThreadPoolExecutor(2) as pool:
        for step, offset in enumerate(range(0, len(rows), 4), 1):
            pieces = [rows[offset : offset + 2], rows[offset + 2 : offset + 4]]
            futures = [pool.submit(backward, i, b) for i, b in enumerate(pieces) if b]
            measured = [f.result() for f in futures]
            total = sum(n for _, n, _ in measured)
            if total != sum(map(len, pieces)) or any(
                not torch.isfinite(torch.tensor(v)) for v, _, _ in measured
            ):
                raise ValueError("Input exceeded context or nonfinite loss")
            for i, (_, n, t) in enumerate(measured):
                tokens += t
                examples[i] += n
            # Transport only small adapters across PCIe. Some tasks leave a parameter unused.
            for i in range(len(measured)):
                for p in params[i]:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
            grad = flat(params[0], True)
            if len(measured) == 2:
                grad.add_(flat(params[1], True).cpu().to(grad.device))
            grad.div_(total)
            for p, g in zip(params[0], grad.split([p.numel() for p in params[0]])):
                p.grad.copy_(g.reshape_as(p))
            torch.nn.utils.clip_grad_norm_(params[0], 1.0, error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = 4e-5 * min(1.0, step / 32)
            opt.step()
            with torch.no_grad():
                update = flat(params[0]).cpu().to("cuda:1")
                for p, v in zip(
                    params[1], update.split([p.numel() for p in params[1]])
                ):
                    p.copy_(v.reshape_as(p))
            if step % 40 == 0 or step == 1:
                print(
                    "step",
                    step,
                    "of",
                    (len(rows) + 3) // 4,
                    "rows",
                    examples,
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
                if (
                    torch.cuda.mem_get_info(1)[0] < 5 * 1024**3
                    or time.monotonic() - start > 1500
                ):
                    raise RuntimeError("Resource ceiling")
    if not torch.equal(flat(params[0]).cpu(), flat(params[1]).cpu()):
        raise ValueError("Terminal replicas differ")
    models[0].save(weight)
    elapsed = time.monotonic() - start
    end = [board_energy(i) for i in range(2)]
    atom(
        receipt_path,
        dict(
            weights=checksum(weight),
            repeated_full=repeated,
            parent=checksum(parent),
            reservation=checksum(report / "reservation.json"),
            examples=examples,
            supervised_tokens=tokens,
            updates=step,
            seconds=elapsed,
            trainable=sum(p.numel() for p in params[0]),
            total_parameters=sum(p.numel() for p in models[0].model.parameters()),
            gpu=[torch.cuda.get_device_name(i) for i in range(2)],
            ids=os.environ["CUDA_VISIBLE_DEVICES"].split(","),
            peak_allocated_bytes=[torch.cuda.max_memory_allocated(i) for i in range(2)],
            board_joules=[
                (b - a) / 1000 if a is not None and b is not None else None
                for a, b in zip(counters, end)
            ],
            synced_exact=True,
            code=checksum(Path(__file__)),
        ),
    )


def evaluate_on_device(arms, i):
    torch.set_num_threads(1)
    torch.cuda.set_device(i)
    torch.cuda.set_per_process_memory_fraction(0.45, i)
    torch.manual_seed(61211)
    rows = read(DATA / "test.json")
    if (
        checksum(DATA / "test.json") != read(REPORT / "reservation.json")["test"]
        or checksum(WEIGHT) != read(REPORT / "fit.json")["weights"]
    ):
        raise ValueError("Test or candidate changed")
    for r in rows:
        for k in ("full", "missing"):
            p = Path(r[k])
            if p.stem != checksum(p):
                raise ValueError("Pixels changed")
    old = [r for r in read(FOLDER / "rows.json") if r["split"] == "test"]

    def compare(arm, i):
        torch.cuda.set_device(i)
        device = "cuda:" + str(i)
        if arm == "general":
            net = restore(device, PROMOTED, configuration(checksum(PROMOTED)))
        else:
            weights = {
                "candidate": WEIGHT,
                "bilingual": PARENT,
                "repeat": WEIGHT.with_name("formation-full-repeat.safetensors"),
            }[arm]
            if (
                arm == "repeat"
                and checksum(weights) != read(REPORT / "repeat-fit.json")["weights"]
            ):
                raise ValueError("Repetition control changed")
            net = VisionChat(device, weights)
        out = []

        def generate(head, view, src, path, prompt, limit):
            with Image.open(path) as pic:
                reply = net.answer(prompt, pic.convert("RGB"), limit)
            out.append(
                dict(
                    head=head,
                    view=view,
                    source=src,
                    png=checksum(Path(path)),
                    text=reply["text"],
                    stop=reply["stop"],
                    ids=reply["ids"],
                )
            )

        for r in rows:
            peers = [s for s in rows if s["kind"] == r["kind"]]
            donor = peers[(peers.index(r) + 1) % len(peers)]
            for view, src, key in [
                ("full", r, "full"),
                ("exchanged", donor, "full"),
                ("missing", r, "missing"),
            ]:
                generate(r["head"], view, src["head"], src[key], QUESTION, 96)
        if arm in ("repeat", "candidate"):
            questions = (
                "这张图里的字是怎么造的？书里有没有说哪一部分表示意思、哪一部分提示读音？再说说图中有哪些时期的字形。",
                "读一下这页。古书怎样说明这个字的来历？请把构形和页上实际出现的字形类别都讲给我听。",
                "能用中文讲讲这里的造字依据吗？如果画的是东西，画的是什么？如果部件分工不同，请分别点出来，也说说展示了哪几种写法。",
            )
            extra = []
            for kind in ("compound", "depiction"):
                selected = [r for r in rows if r["kind"] == kind][:6]
                for j, r in enumerate(selected):
                    prompt = questions[j % 3]
                    generate(r["head"], "paraphrase", r["head"], r["full"], prompt, 120)
                    extra.append(dict(out.pop(), prompt=prompt))
            atom(REPORT / (arm + "-paraphrase.json"), extra)
        if arm in ("repeat", "candidate"):
            for r in old:
                generate(
                    r["head"],
                    "bilingual",
                    r["head"],
                    FOLDER / (r["image"] + ".png"),
                    r["prompt"],
                    160,
                )
        atom(REPORT / (arm + ".json"), out)
        print("evaluated", arm, len(out), flush=True)

    for arm in arms:
        compare(arm, i)


def evaluate(repeated=False, include_control=False):
    if repeated:
        evaluate_on_device(["repeat"], 0)
        return
    # Transformers uses process-wide default-device contexts during model restoration.
    with ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as workers:
        a = workers.submit(
            evaluate_on_device,
            ["candidate", "repeat"] if include_control else ["candidate"],
            0,
        )
        b = workers.submit(evaluate_on_device, ["bilingual", "general"], 1)
        for future in (a, b):
            future.result()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["fit", "evaluate", "fit-repeat", "evaluate-repeat", "evaluate-all"],
    )
    args = p.parse_args()
    with ExitStack() as stack:
        for path in [gpu_lock(), gpu_lock().with_name("ilm_gpu1.lock")]:
            f = stack.enter_context(path.open("a"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if torch.cuda.device_count() != 2:
            raise RuntimeError("Exactly two devices required")
        for i in range(2):
            if torch.cuda.mem_get_info(i)[0] < 13 * 1024**3:
                raise RuntimeError("Insufficient headroom")
            torch.cuda.set_per_process_memory_fraction(0.45, i)
        torch.set_num_threads(1)
        torch.manual_seed(61211)
        if args.action.startswith("fit"):
            fit(args.action == "fit-repeat")
        else:
            evaluate(args.action == "evaluate-repeat", args.action == "evaluate-all")
