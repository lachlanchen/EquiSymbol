"""Read atomic training receipts for the local chat without loading any model."""
import fcntl
import json
import os
import re
from pathlib import Path


def read_receipt(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def live_owner(work):
    try:
        with (work/"owner.lock").open("r") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


def study_process(lock_path, proc=Path("/proc")):
    try:
        file = lock_path.stat()
        address = (os.major(file.st_dev), os.minor(file.st_dev), file.st_ino)
        for line in (proc/"locks").read_text().splitlines():
            parts = line.split()
            if len(parts) < 6 or parts[1:4] != ["FLOCK", "ADVISORY", "WRITE"]:
                continue
            major, minor, inode = parts[5].split(":")
            if (int(major, 16), int(minor, 16), int(inode)) != address:
                continue
            command = (proc/parts[4]/"cmdline").read_bytes().split(b"\x00")
            if b"-m" in command:
                return command[command.index(b"-m")+1].decode()
    except (OSError, ValueError, IndexError):
        return None


def current_study(work, public):
    from research.vision_paths import gpu_lock
    long_dir = work/"long-vision-v1"
    owner = read_receipt(long_dir/"owner.json")
    if owner and study_process(gpu_lock().with_name(f"ilm_gpu{owner['gpu']}.lock")) == "research.train_long_vision":
        progress = read_receipt(long_dir/"progress.json")
        best = read_receipt(long_dir/"best.json")
        return dict(label="Training the visual language model", steps=progress.get("step", 0),
                    rows=sum(progress.get("domains", {}).values()), total=owner["max_steps"] * owner["batch"],
                    target_tokens=progress.get("supervised_tokens", 0), gpu=owner["gpu"],
                    best_dev_nats=best.get("loss"), budget_seconds=owner["max_active_seconds"])
    stage = work/"reference-book-stage"/".local/multimodal"
    for study, folder, label in (
        ("reference-books", "reference-book-stage", "Training on dictionary entries and reading questions"),
        ("grounded-pages", "grounded-page-stage", "Training on pictured articles and dictionary entries"),
    ):
        training = work/folder/".local/multimodal"/"rounds"
        if study_process(training/"training.lock") == "research.train_vision_chat":
            key = read_receipt(public/study/"preparation.json").get("train", {}).get("sha256")
            progress = read_receipt(training/key/"progress.json") if key else {}
            return dict(label=label, **{k:progress[k] for k in ("rows","total","steps","seconds") if k in progress})
    if study_process(stage/"reference-books/evaluation.lock") == "research.vision_reference_evaluation":
        return dict(label="Checking book explanations and bilingual reading before promotion")
    try:
        module = study_process(gpu_lock())
    except FileNotFoundError:
        return None
    if module == "research.train_paired_reading":
        progress = read_receipt(work/"paired-reading/progress.json")
        count = read_receipt(public/"paired-reading/reservation.json").get("articles", {}).get("train", 0)
        return dict(label="Training on paired Chinese reading questions", rows=progress.get("rows", 0),
                    steps=progress.get("steps", 0), total=2 * count)
    labels = {"research.vision_paired_eval": "Checking natural Chinese questions and evidence retention",
              "research.vision_page_utility": "Training and evaluating dictionary-calibrated page selection",
              "research.vision_page_evidence": "Learning and testing visual evidence selection",
              "research.vision_grounded_evaluation": "Measuring held page answers and general language retention",
              "research.vision_average_score": "Evaluating five averaged checkpoints",
              "research.vision_transfer": "Checking bilingual reading and unseen book pages",
              "research.vision_attention_control": "Training and evaluating the conventional comparison",
              "research.vision_readout_cost": "Measuring supervised readout cost",
              "research.vision_batch_study": "Checking batched gradients and training speed"}
    if module not in labels:
        return None
    status = {"label": labels[module]}
    folder = {"research.vision_attention_control":"attention-control", "research.vision_batch_study":"batched"}.get(module)
    if folder:
        progress = read_receipt(work/folder/"progress.json")
        if progress:
            status.update(rows=progress["pos"], steps=progress["steps"], total=read_receipt(public/"data.json")["train"]["n"])
    return status


def snapshot(work=Path(".local/multimodal"), public=Path("evidence/multimodal")):
    state = read_receipt(work/"owner.json")
    active = live_owner(work)
    phase = state.get("state", "offline") if active else "offline"
    manifest = state.get("manifest", "")
    info = {}
    if re.fullmatch("[0-9a-f]{64}", manifest):
        progress = read_receipt(work/"rounds"/manifest/"progress.json")
        info = {key:progress[key] for key in ("rows","total","steps","targets","seconds","skipped") if key in progress}
        if active and phase == "training_or_evaluating":
            if not progress:
                phase = "preparing_or_evaluating_original"
            elif progress["rows"] == progress["total"]:
                phase = "evaluating_update"
            else:
                phase = "training"
    rounds = []
    for path in sorted((public/"rounds").glob("*/result.json"), key=lambda p:p.stat().st_mtime_ns):
        data = read_receipt(path)
        if data:
            rounds.append(dict(manifest=data["bindings"]["train"],accepted=data["decision"]["accepted"],
                               steps=data["steps"],targets=data["targets"]))
    return dict(phase=phase, progress=info, completed=rounds, study=current_study(work,public))
