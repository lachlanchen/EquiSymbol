"""Continue the fitted Plane reader on a local sequence of corrections.

python -m equisymbol.learn_pages train lessons.jsonl my-fit
python -m equisymbol.learn_pages train more.jsonl next-fit --resume my-fit
python -m equisymbol.learn_pages ask next-fit 'What is the total?' answer --page bill.png

Only the ten low-rank rotations change. Keep the original 8B model intact.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load, save

from . import gain_release, language, reading_recipes, sightline_model
from .visual_dialogue import (
    network,
    prompt,
    reading_edition,
    reading_gain,
    sightline,
    surface,
)
from .visual_dialogue import (
    reading_rotation as rotate,
)
from .visual_dialogue.lesson_training import integer

PLANE = reading_recipes.ROTATIONS["plane"]
ANCHOR = rotate.ROOT / "plane.safetensors"
BATCH = 8
LR = 0.0003
RADIUS = 0.35
CAP = 48
VERSION = "local-lessons/1"
CONFIG = dict(
    batch=BATCH,
    lr=LR,
    radius=RADIUS,
    clip=1.0,
    betas=[0.9, 0.999],
    eps=1e-8,
    decay=0.0,
    cap=CAP,
    origin=gain_release.ORIGIN,
    initial=PLANE,
    step="adam",
    scores="all legal painted actions and both stops",
)


def digest(blob):
    return sha256(blob).hexdigest()


def encoded(data):
    return (
        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def distance2(vectors, anchor):
    """Squared Frobenius distance of each block in O(width) time.

    Each rotation is identity plus a rank-two product LR. The difference
    is AB with A = [L, L0] and B = [R; -R0]. The two Gram matrices are
    four by four. Evaluate the certificate in binary64.
    """
    a, b = rotate.plane(vectors.double())
    c, d = rotate.plane(anchor.double())
    left = torch.cat((a, c), -1)
    right = torch.cat((b, -d), -2)
    return ((left.mT @ left) * (right @ right.mT)).sum((-2, -1)).clamp_min(0)


@torch.no_grad()
def constrain(vectors, anchor, radius=RADIUS):
    """Enforce a per-block constraint from the same anchor across restarts."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Use a positive distance limit")
    rotate.check("plane", anchor)
    rotate.check("plane", vectors)
    d = distance2(vectors, anchor).sqrt()
    initial = d.clone()
    changed = d > radius
    for i in range(12):
        if not bool((d > radius).any()):
            break
        amount = (
            (0.98 * radius / d.clamp_min(1e-30)) if i < 3 else torch.full_like(d, 0.5)
        )
        trial = torch.lerp(anchor, vectors, amount.float()[:, None, None])
        vectors.copy_(torch.where((d > radius)[:, None, None], trial, vectors))
        rotate.check("plane", vectors)
        d = distance2(vectors, anchor).sqrt()
    if not bool((d <= radius).all()):
        raise ArithmeticError("Uncertified rotation")
    return dict(
        proposed=float(initial.max()),
        distance=float(d.max()),
        constrained=int(changed.sum()),
    )


def _keys(items):
    result = {}
    for k, v in items:
        if k in result:
            raise ValueError("Duplicate JSON field")
        result[k] = v
    return result


def _asset(root, name):
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Use a relative file in the lesson directory")
    path = (root / rel).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Use a regular file in the lesson directory")
    with path.open("rb") as f:
        data = f.read((32 << 20) + 1)
    if not 0 < len(data) <= (32 << 20):
        raise ValueError("Use a file up to 32 MiB")
    return data


def parse(raw, root):
    """Resolve paths as inert bytes. Nothing named by a lesson is executed."""
    if len(raw) > 1 << 16:
        raise ValueError("Oversized lesson")
    row = json.loads(raw.decode("utf8"), object_pairs_hook=_keys)
    if not isinstance(row, dict) or any(
        not isinstance(v, str) or not v.strip() for v in row.values()
    ):
        raise ValueError("Use nonempty strings")
    fields = {}
    for k in ("question", "page", "answer"):
        names = [x for x in (k, k + "_file") if x in row]
        if len(names) > 1 or (not names and k != "page"):
            raise ValueError("Supply one " + k)
        if names:
            v = row[names[0]]
            fields[k] = v if names[0] == k else _asset(root, v)
    if len(fields) != len(row):
        raise ValueError("Unknown field")
    return fields


def signature(row):
    """Bind content and modality independently of path or JSON whitespace."""
    return digest(
        encoded(
            {
                k: [type(v).__name__, digest(v if isinstance(v, bytes) else v.encode())]
                for k, v in row.items()
            }
        )
    )


def inspect(path):
    src = Path(path).resolve(strict=True)
    if not src.is_file():
        raise ValueError("Use a lesson file")
    marks = []
    with src.open("rb") as f:
        while raw := f.readline(65537):
            try:
                marks.append(signature(parse(raw, src.parent)))
            except (OSError, ValueError) as e:
                raise ValueError(f"Invalid lesson on line {len(marks)+1}: {e}") from e
    if not marks:
        raise ValueError("No lessons")
    return src, marks


def read_rows(path, marks):
    with path.open("rb") as f:
        for i, m in enumerate(marks):
            row = parse(f.readline(65537), path.parent)
            if signature(row) != m:
                raise ValueError(f"Lesson {i+1} changed")
            yield row
        if f.read(1):
            raise ValueError("New lessons appeared")


def answer_codes(value):
    """All supervised content must survive visible readback before use."""
    if isinstance(value, bytes):
        packet = language._receive(value)
        if packet.unidentified:
            raise ValueError(
                "An untranscribed drawing cannot supervise a lexical response"
            )
        value = "".join(packet.characters)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Need a nonempty transcribable answer")
    p = surface.partner().joint.alphabet
    codes = p.encode(value)
    if not 0 < len(codes) < CAP:
        raise ValueError("Use 1 to 47 answer actions")
    # One BPE action can end inside a UTF-8 character. Preserve those
    # boundaries through the same optical alphabet as generation.
    folded = tuple(p.feedback(int(c)) for c in codes)
    if folded != codes:
        raise ArithmeticError("Target ink changed its content")
    return folded + (surface.STOPS[-1],)


def make(model, reader, r):
    q = model.see(r["question"]).read()
    p = model.see(r["page"]).read() if "page" in r else None
    request, direct = sightline.native(reader.proc, q, p, False, "whole", True)
    if direct or len(request.planes) != (1 if p is None else 2):
        raise RuntimeError("Expected the full visual request")
    return request, answer_codes(r["answer"])


def paint_loss(scores, labels):
    """Conditional on legal outputs. Both ways of ending are valid."""
    if scores.ndim != 2 or scores.shape != (len(labels), surface.SIZE):
        raise ValueError("Incorrect projection dimensions")
    if (
        not labels
        or labels[-1] != surface.STOPS[-1]
        or any(not 0 <= k < surface.CONTENT for k in labels[:-1])
    ):
        raise ValueError("Internal or unclosed answer")
    valid = torch.cat(
        (scores[:, : surface.CONTENT], scores[:, list(surface.STOPS)]), dim=1
    ).float()
    sel = valid[torch.arange(len(labels) - 1, device=scores.device), list(labels[:-1])]
    close = valid[-1, -2:].logsumexp(0)
    return (valid.logsumexp(-1) - torch.cat((sel, close.reshape(1)))).mean()


def forward(net, turn):
    q, labels = turn
    device = net.lm_head.weight.device
    data, n, _ = prompt.batch(net.model, [q], device=device, completion=[labels])
    h = network.full(net.model, data).last_hidden_state[0, n[0] - 1 :]
    return paint_loss(net.lm_head(h), labels)


def tensor_id(t):
    return digest(t.detach().contiguous().cpu().numpy().tobytes())


def origin():
    return rotate.read("plane", digest=PLANE, file=ANCHOR).vectors.detach().clone()


@dataclass(frozen=True)
class State:
    vectors: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    step: int
    examples: int
    chain: str

    @classmethod
    def initial(cls):
        w = origin()
        return cls(w, torch.zeros_like(w), torch.zeros_like(w), 0, 0, PLANE)

    def check(self):
        rotate.check("plane", self.vectors)
        if (
            not integer(self.step)
            or not integer(self.examples)
            or (
                not 0 <= self.step <= self.examples <= self.step * BATCH
                or not re.fullmatch("[0-9a-f]{64}", self.chain)
            )
        ):
            raise ValueError("Corrupt update history")
        for t in (self.vectors, self.first, self.second):
            if (
                t.device.type != "cpu"
                or t.shape != self.vectors.shape
                or t.dtype != torch.float32
                or not bool(t.isfinite().all())
            ):
                raise ValueError("Invalid Adam checkpoint")
        if bool((self.second < 0).any()):
            raise ValueError("Invalid second moment")
        if not bool((distance2(self.vectors, origin()) <= RADIUS**2 + 1e-10).all()):
            raise ValueError("Update moved beyond the anchor")

    @property
    def identity(self):
        return digest(
            encoded(
                [
                    CONFIG,
                    self.step,
                    self.examples,
                    self.chain,
                    tensor_id(self.vectors),
                    tensor_id(self.first),
                    tensor_id(self.second),
                ]
            )
        )


def fresh(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError("Choose an unused checkpoint directory")
    return path


def write(path, state, record):
    """Immutable restart point. No gradients, model objects or page text."""
    path = fresh(path)
    state.check()
    assets = {
        "weights.safetensors": save({"vectors": state.vectors.contiguous()}),
        "adam.safetensors": save(
            {"mean": state.first.contiguous(), "square": state.second.contiguous()}
        ),
    }
    meta = dict(
        version=VERSION,
        config=CONFIG,
        step=state.step,
        examples=state.examples,
        chain=state.chain,
        state_sha256=state.identity,
        progress=record,
        files={k: digest(v) for k, v in assets.items()},
    )
    assets["fit.json"] = encoded(meta)
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as work:
        for k, v in assets.items():
            (Path(work) / k).write_bytes(v)
        fresh(path)
        Path(work).rename(path)
    return meta


def restore(path, pin=None, *, training=True):
    """Deployment deliberately opens neither the optimizer nor the lessons."""
    path = Path(path)
    raw = (path / "fit.json").read_bytes()
    if pin is not None and digest(raw) != pin:
        raise ValueError("Wrong checkpoint receipt")
    meta = json.loads(raw, object_pairs_hook=_keys)
    if meta["version"] != VERSION or meta["config"] != CONFIG:
        raise ValueError("Incompatible model, anchor or settings")

    def get(name):
        here = path / name
        if not here.is_file() or here.stat().st_size > 2**21:
            raise ValueError("Invalid tensor file")
        value = here.read_bytes()
        if digest(value) != meta["files"][name]:
            raise ValueError("Corrupt checkpoint")
        return load(value)

    weights = get("weights.safetensors")
    if weights.keys() != {"vectors"}:
        raise ValueError("Unexpected weight")
    v = weights["vectors"]
    rotate.check("plane", v)
    if not bool((distance2(v, origin()) <= RADIUS**2 + 1e-10).all()):
        raise ValueError("Out of bounds")
    if not training:
        return v, meta
    moments = get("adam.safetensors")
    if moments.keys() != {"mean", "square"}:
        raise ValueError("Unexpected optimizer state")
    state = State(
        v,
        moments["mean"],
        moments["square"],
        meta["step"],
        meta["examples"],
        meta["chain"],
    )
    state.check()
    if meta["state_sha256"] != state.identity:
        raise ValueError("Inconsistent restart")
    return state, meta


class Update:
    def __init__(self, state, device):
        state.check()
        self.delta = rotate.Rotation("plane")
        self.delta.load_state_dict({"vectors": state.vectors})
        self.delta.to(device)
        self.z = self.delta.vectors
        self.anchor = origin().to(device)
        self.op = torch.optim.Adam(
            [self.z],
            lr=LR,
            betas=tuple(CONFIG["betas"]),
            eps=CONFIG["eps"],
            foreach=False,
            fused=False,
        )
        self.op.state[self.z].update(
            step=torch.tensor(float(state.step), dtype=torch.float32),
            exp_avg=state.first.to(device).clone(),
            exp_avg_sq=state.second.to(device).clone(),
        )
        self.step, self.examples, self.chain = state.step, state.examples, state.chain

    def finish(self, marks):
        if not 1 <= len(marks) <= BATCH or self.z.grad is None:
            raise ValueError("Missing lessons or gradient")
        norm = torch.nn.utils.clip_grad_norm_(
            [self.z], 1.0, error_if_nonfinite=True, foreach=False
        )
        self.op.step()
        summary = constrain(self.z, self.anchor)
        self.examples += len(marks)
        self.step += 1
        self.chain = digest(encoded([self.chain, self.step, marks]))
        return dict(
            step=self.step,
            examples=self.examples,
            chain=self.chain,
            gradient=float(norm),
            **summary,
        )

    def snapshot(self):
        state = self.op.state[self.z]
        if state["step"].item() != self.step:
            raise ArithmeticError("Step mismatch")

        def copy(t):
            return t.detach().cpu().clone()

        return State(
            copy(self.z),
            copy(state["exp_avg"]),
            copy(state["exp_avg_sq"]),
            self.step,
            self.examples,
            self.chain,
        )


def run_update(model, reader, u, rows, marks):
    u.op.zero_grad(set_to_none=True)
    losses = []
    with u.delta.apply_to(reader.net.model, accumulate=True):
        for data in rows:
            request, labels = make(model, reader, data)
            loss = forward(reader.net, (request, labels))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Loss diverged")
            (loss / len(marks)).backward()
            losses.append((float(loss.detach()), len(request.ids), len(labels)))
            del loss, request
    return dict(u.finish(marks), measurements=losses)


def brief(m):
    return {
        "step": m["step"],
        "state_sha256": m["state_sha256"],
        "examples": m["examples"],
        "weights": m["files"]["weights.safetensors"],
        "receipt": digest(encoded(m)),
    }


def train(
    model,
    lessons,
    out,
    *,
    resume=None,
    recover=None,
    interval=32,
    limit=None,
    emit=None,
):
    """Continue from a completed fit or recover a partial fit of this exact file."""
    start = time.perf_counter()
    if resume is not None and recover is not None:
        raise ValueError("Choose continuation or recovery")
    out = fresh(out)
    src, marks = inspect(lessons)
    key = digest(encoded(marks))
    rows = read_rows(src, marks)
    if (
        not integer(interval)
        or interval < 0
        or (limit is not None and (not integer(limit) or limit < 1))
    ):
        raise ValueError("Invalid step count")
    parent, meta = (
        (State.initial(), {})
        if resume is None and recover is None
        else restore(recover if recover is not None else resume)
    )
    done = []
    root = parent.identity
    if recover is not None:
        prev = meta["progress"]
        if prev["data"] != key or prev["completed"]:
            raise ValueError("Recovery requires the same incomplete course")
        done = prev["updates"]
        root = prev["start"]
        if (
            not done
            or done[-1]["chain"] != parent.chain
            or len(done) * BATCH >= len(marks)
        ):
            raise ValueError("Inconsistent progress")
        for _ in range(len(done) * BATCH):
            next(rows)
    elif resume is not None and not meta["progress"]["completed"]:
        raise ValueError("Use recover to finish the existing lessons first")
    offset = len(done)

    def trace(closed):
        return dict(
            start=root,
            loaded=parent.identity,
            data=key,
            length=len(marks),
            completed=closed,
            resumed_after=offset,
            updates=done,
            run_seconds=time.perf_counter() - start,
        )

    with model._lock, reading_recipes.writer(model._writers.app, "original") as reader:
        net = reader.net
        if net.training or any(p.requires_grad for p in net.parameters()):
            raise ValueError("Expected frozen evaluation weights")
        base = reading_gain.identity(reading_gain.snapshot(net.model))
        if base != CONFIG["origin"]:
            raise ValueError("Wrong backbone gains")
        u = Update(parent, net.lm_head.weight.device)
        for i in range(offset * BATCH, len(marks), BATCH):
            keys = marks[i : i + BATCH]
            line = run_update(model, reader, u, (next(rows) for _ in keys), keys)
            if len(done) == offset:
                line["first_state_sha256"] = u.snapshot().identity
            done.append(line)
            full = i + len(keys) == len(marks)
            halt = limit is not None and len(done) - offset >= limit
            if emit:
                emit(line)
            if full or halt:
                if full and next(rows, None) is not None:
                    raise RuntimeError("Lesson count changed")
                break
            if interval and len(done) % interval == 0:
                d = out.with_name(out.name + "-step-" + str(u.step))
                write(d, u.snapshot(), trace(False))
        result = u.snapshot()
        if reading_gain.identity(reading_gain.snapshot(net.model)) != base:
            raise ArithmeticError("Backbone changed")
    return write(out, result, trace(full))


class Personal:
    """One learned rotation on a frozen visual reader."""

    def __init__(self, model, reader, sha):
        self.core, self.reader, self.sha = model, reader, sha

    def ask(self, question, *, page=None, limit=192):
        if self.reader is None:
            raise RuntimeError("Closed reader")
        if not integer(limit) or not 1 <= limit <= 512:
            raise ValueError("Use a limit from 1 to 512")
        with self.core._lock:
            items = {"question": self.core.see(question)}
            q = items["question"].read()
            p = None
            if page is not None:
                items["page"] = self.core.see(page)
                p = items["page"].read()
            res = self.reader.read(q, page=p, sight=True, mode="whole", limit=limit)
            info, files = res.export()
            files["answer.png"], info["boxes"] = reading_edition.printed(
                res.answer.displayed
            )
            info.update(
                operation="ask",
                writer="local",
                weights_sha256=self.sha,
                page_budget=None if p is None else 896,
            )
            return language._reply(info, files, items)


@contextmanager
def personal(model, checkpoint, *, pin=None):
    vectors, meta = restore(checkpoint, pin, training=False)
    sign = meta["files"]["weights.safetensors"]
    delta = rotate.Rotation("plane")
    delta.load_state_dict({"vectors": vectors}, strict=True)
    delta.requires_grad_(False).eval()
    with model._lock, reading_recipes.writer(model._writers.app, "original") as base:
        parts = dict(base.about["components"], location=0, adaptation=rotate.COUNT)
        info = dict(
            base.about,
            arm="local",
            adapter_sha256=sign,
            gain_origin_sha256=CONFIG["origin"],
            components=parts,
            parameters=sum(parts.values()),
            spatial=None,
            backbone=base.about["source"],
            source=base.about["source"] + " + local rotations",
        )
        with rotate.install(base.net.model, delta, origin=CONFIG["origin"]):
            reader = sightline_model.Reader(
                base.net, base.proc, info, eye=base.camera.eye
            )
            reader.lock = base.lock
            agent = Personal(model, reader, sign)
            try:
                yield agent
            finally:
                agent.reader = None
                agent.core = None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action", required=True)
    t = modes.add_parser(
        "train", help="Start from Plane or continue from a completed checkpoint"
    )
    t.add_argument("lessons", type=Path)
    t.add_argument("out", type=Path)
    group = t.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--recover", type=Path)
    t.add_argument(
        "--every",
        type=int,
        default=32,
        help="Save an immutable checkpoint this often, 0 for final only",
    )
    a = modes.add_parser("ask", help="Read with one saved checkpoint")
    a.add_argument("checkpoint", type=Path)
    a.add_argument("question")
    a.add_argument("out", type=Path)
    a.add_argument("--page", type=Path)
    a.add_argument(
        "--file", action="store_true", help="The question is an image or .eqg path"
    )
    a.add_argument("--pin", help="Expected SHA256 of fit.json")
    a.add_argument("--limit", type=int, default=192)
    for sub in [t, a]:
        sub.add_argument("--folder")
        sub.add_argument("--device", default="0", choices=("0", "1"))
    o = p.parse_args(argv)
    fresh(o.out)
    if o.action == "train":
        inspect(o.lessons)

    def emit(row):
        if row["step"] == 1 or row["step"] % 8 == 0:
            print(
                "update",
                row["step"],
                "examples",
                row["examples"],
                "max distance",
                round(row["distance"], 6),
                "constrained",
                row["constrained"],
                flush=True,
            )

    with language.open_model(o.device, folder=o.folder) as model:
        if o.action == "train":
            meta = train(
                model,
                o.lessons,
                o.out,
                resume=o.resume,
                recover=o.recover,
                interval=o.every,
                emit=emit,
            )
            print(json.dumps(brief(meta)), flush=True)
        else:
            with personal(model, o.checkpoint, pin=o.pin) as agent:
                reply = agent.ask(
                    Path(o.question) if o.file else o.question,
                    page=o.page,
                    limit=o.limit,
                )
                reply.save(o.out)
                print(
                    json.dumps(
                        dict(text=reply.text, stop=reply.stop), ensure_ascii=False
                    )
                )


if __name__ == "__main__":
    main()
