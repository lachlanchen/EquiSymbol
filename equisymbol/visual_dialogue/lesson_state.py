"""Write one resumable AdamW state or one portable visual update in safetensors."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors.torch import load_file, save_file
import torch

from .lesson_data import identifier, unambiguous

VERSION = "sightline-lessons/1"
LATEST = "checkpoint.json"
FINAL = "fit.json"


def hashfile(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def persist(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, obj):
    raw = (
        json.dumps(
            obj, allow_nan=False, sort_keys=True, ensure_ascii=False, indent=2
        ).encode()
        + b"\n"
    )
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
            persist(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unambiguous)


@contextmanager
def writing(folder, *, resume):
    root = Path(folder)
    if not resume:
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a local training directory")
    with (root / ".lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("An update is already in progress") from e
        if (root / FINAL).exists():
            raise FileExistsError(
                "The model is complete. Start another collection in a new folder."
            )
        if resume and not (root / LATEST).is_file():
            raise ValueError("There is no completed checkpoint to resume")
        yield root


def read_tensor_file(path, pin):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 1 << 30
        or hashfile(path) != pin
    ):
        raise ValueError("Missing or changed update")
    data = load_file(path, device="cpu")
    for v in data.values():
        if v.dtype != torch.float32 or not bool(torch.isfinite(v).all()):
            raise ValueError("Expected finite float32 tensors")
    return data


def save(root, data, *, final):
    with NamedTemporaryFile(dir=root, delete=False) as f:
        tmp = Path(f.name)
    try:
        for x in data.values():
            if x.dtype != torch.float32 or not torch.isfinite(x).all().item():
                raise ValueError("Non-finite or unexpected weights")
        save_file(data, tmp)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        digest = hashfile(tmp)
        target = root / (
            "reader.safetensors" if final else f"state-{digest}.safetensors"
        )
        if target.is_symlink():
            raise ValueError("Unexpected link")
        if target.exists():
            if hashfile(target) != digest:
                raise FileExistsError("A different update is present")
        else:
            os.link(tmp, target)
        persist(root)
        return digest
    finally:
        tmp.unlink(missing_ok=True)


def weights(delta):
    return {
        k: v.detach().float().cpu().contiguous() for k, v in delta.named_parameters()
    }


def before_load(delta, stored):
    expected = dict(delta.named_parameters())
    if stored.keys() != expected.keys() or any(
        v.shape != expected[k].shape for k, v in stored.items()
    ):
        raise ValueError("The learned matrices do not fit the visual model")


def training_state(delta, op, index):
    data = weights(delta)
    for name, p in delta.named_parameters():
        s = op.state[p]
        if set(s) != {"exp_avg", "exp_avg_sq", "step"} or s["step"].item() != index:
            raise ValueError("Incomplete optimizer step")
        for k, v in s.items():
            data[f"{k}/{name}"] = v.detach().cpu().contiguous()
    return data


def snapshot(root, config, delta, op, history):
    if not history:
        raise ValueError("Checkpoint after at least one step")
    step = len(history)
    old = None
    if (root / LATEST).is_file():
        old = read_json(root / LATEST)
        if old["config"] != config or step <= old["completed"]:
            raise ValueError("Unrelated or obsolete update")
    fingerprint = save(root, training_state(delta, op, step), final=False)
    meta = dict(
        version=VERSION,
        config=config,
        completed=step,
        state=fingerprint,
        history=history,
    )
    write_json(root / LATEST, meta | dict(check=identifier(meta)))
    # Remove only the previous generated optimizer state of this same fit.
    if (
        old
        and old["state"] != fingerprint
        and identifier({k: v for k, v in old.items() if k != "check"}) == old["check"]
    ):
        key = old["state"]
        if (
            isinstance(key, str)
            and len(key) == 64
            and all(c in "0123456789abcdef" for c in key)
        ):
            retired = root / f"state-{key}.safetensors"
            if (
                retired.is_file()
                and not retired.is_symlink()
                and hashfile(retired) == key
            ):
                retired.unlink()
    return fingerprint


def resume(root, config, delta, op):
    received = read_json(root / LATEST)
    if (
        received.pop("check") != identifier(received)
        or received["version"] != VERSION
        or received["config"] != config
    ):
        raise ValueError("Checkpoint, source collection or optimizer settings changed")
    step = received["completed"]
    if not (0 < step <= config["steps"] and step == len(received["history"])):
        raise ValueError("Incorrect checkpoint length")
    pin = received["state"]
    if len(pin) != 64 or set(pin) - set("0123456789abcdef"):
        raise ValueError("Missing checkpoint digest")
    data = read_tensor_file(root / f"state-{pin}.safetensors", pin)
    matrix = {k: v for k, v in data.items() if "/" not in k}
    before_load(delta, matrix)
    if len(data) != 4 * len(matrix) or len(op.param_groups) != 1:
        raise ValueError("Unexpected state size")
    pending = {}
    for name, p in delta.named_parameters():
        s = {k: data[f"{k}/{name}"] for k in ("step", "exp_avg", "exp_avg_sq")}
        if (
            s["step"].shape != ()
            or s["step"].item() != step
            or not (p.shape == s["exp_avg"].shape == s["exp_avg_sq"].shape)
        ):
            raise ValueError("Wrong optimizer state")
        pending[p] = {
            k: v.to(p.device if k != "step" or op.param_groups[0]["fused"] else "cpu")
            for k, v in s.items()
        }
    delta.load_state_dict(matrix, strict=True)
    op.state.clear()
    op.state.update(pending)
    return received["history"], pin


def finish(root, config, delta, history, **extra):
    if not history or len(history) != config["steps"]:
        raise ValueError("Only a terminal state can be released")
    weight = save(root, weights(delta), final=True)
    result = dict(
        version=VERSION,
        config=config,
        weights=weight,
        parameters=sum(p.numel() for p in delta.parameters()),
        history=identifier(history),
        **extra,
    )
    write_json(root / FINAL, result)
    return result


def restore(root, delta, revision):
    root = Path(root)
    card = read_json(root / FINAL)
    if (
        card["version"] != VERSION
        or card["config"]["revision"] != revision
        or card["parameters"] != sum(p.numel() for p in delta.parameters())
    ):
        raise ValueError("Different pretrained model or projection")
    params = read_tensor_file(root / "reader.safetensors", card["weights"])
    before_load(delta, params)
    delta.load_state_dict(params, strict=True)
    return card
