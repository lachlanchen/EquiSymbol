"""Read atomic training receipts for the local chat without loading any model."""
import fcntl
import json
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
    return dict(phase=phase, progress=info, completed=rounds)
