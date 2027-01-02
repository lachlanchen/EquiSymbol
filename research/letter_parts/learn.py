"""Two terminal camera fits. All randomness that produces a pixel is independent of the readout."""

from hashlib import sha256
import math
import sys
from time import perf_counter
import numpy as np
from rapidfuzz.distance import Levenshtein
from safetensors.torch import load_file, save
import torch
from torch.nn import functional as F

from equisymbol.letter_parts import alphabet as abc, eye
from research.ink_span import study as energy
from . import batch, draw as d, study as s
from .study import c

POLICY = "6f7e0f0e360aa96a0308e60c7db1e66c536f27e8e1788ae88d62a43d51736d41"


def sources():
    return [
        s.R / "learn.py",
        s.E / "eye.py",
        "equisymbol/line_encoder.py",
        "equisymbol/line_alphabet.py",
        "research/train_stream_corpus.py",
        "research/ink_span/study.py",
        "research/named_drawings/study.py",
        "research/answer_runs/study.py",
        "research/open_reading/study.py",
        "tests/test_letter_eye.py",
        "tests/test_letter_source.py",
        c.check(s.A / "training.md", POLICY),
    ]


def release(name):
    if name not in eye.MODES:
        raise ValueError("Unknown camera")
    return name + ".safetensors"


def stamp(model):
    dig = sha256()
    for k, t in sorted(model.state_dict().items()):
        v = t.detach().cpu().contiguous().numpy()
        dig.update(k.encode("ascii"))
        dig.update(str((v.shape, v.dtype)).encode("ascii"))
        dig.update(v)
    return dig.hexdigest()


def restore(name, pin):
    record = s.read(name, pin)
    disk = s.file(record, release(name))
    model = eye.Eye(name)
    model.load_state_dict(load_file(str(disk)), strict=True)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    assert stamp(model) == record["terminal"]
    return model.eval(), record


def schedule(step):
    if not 1 <= step <= d.STEPS:
        raise ValueError("Step outside fixed horizon")
    if step <= 512:
        return 0.001 * step / 512
    t = (step - 512) / (d.STEPS - 512)
    return 0.00003 + 0.00097 * 0.5 * (1 + math.cos(math.pi * t))


def loss(scores, target):
    n, t, m = scores.shape
    assert m == abc.COUNT and target.shape == (n, d.LENGTH)
    logs = scores.float().log_softmax(-1).transpose(0, 1).contiguous()
    return F.ctc_loss(
        logs,
        target.long().contiguous(),
        torch.full((n,), t, dtype=torch.int32),
        torch.full((n,), d.LENGTH, dtype=torch.int32),
        reduction="mean",
        blank=0,
        zero_infinity=False,
    )


@torch.no_grad()
def cpu_check(name, model, pixels, gold, disk):
    """A separate restore on CPU, including running means and glyph tables."""
    source = model.eval().to(device="cpu", memory_format=torch.contiguous_format)
    y = source(pixels)
    separate = eye.Eye(name)
    separate.load_state_dict(load_file(str(disk)), strict=True)
    separate.eval()
    z = separate(pixels)
    assert stamp(source) == stamp(separate) and y.isfinite().all() and y.equal(z)
    output = []
    errors = []
    for v, actual in zip(y.argmax(-1).tolist(), gold.tolist(), strict=True):
        proposal = [k for k, i, j in eye.collapse(v)]
        output.append(proposal)
        errors.append(Levenshtein.distance(proposal, actual))
    return dict(
        rows=len(output),
        frames=y.numel() // abc.COUNT,
        decisions=c.digest(y.argmax(-1).numpy().tobytes()),
        logits=c.digest(y.numpy().tobytes()),
        exact=errors.count(0),
        edits=sum(errors),
        characters=gold.numel(),
        mean_loss=float(loss(y, gold)),
        reopened=True,
    )


def train(mode, pin, control=None):
    if mode not in eye.MODES or (mode == "flat") != (control is None):
        raise ValueError("Run Flat before Parts")
    t, b = s.begin(
        mode,
        *sources(),
        c.check(s.path("batches"), pin),
        *([c.check(s.path("flat"), control)] if control else []),
        gpu=True,
    )
    tick = energy.energy()
    doc = s.read("batches", pin)
    s.read("population", doc["population"])
    records = batch.load(doc)
    assert records.shape == (d.STEPS, d.BATCH, d.LENGTH + 1)
    assert sum(doc["letters"].values()) == doc["total"] == d.STEPS * d.BATCH * d.LENGTH
    assert set(np.unique(records[:, :, 1:])) == set(d.DRAWN)
    torch.manual_seed(s.SEED)
    torch.backends.cudnn.allow_tf32 = True
    net = eye.Eye(mode)
    initial = stamp(net.stem)
    params = dict(
        total=sum(v.numel() for v in net.parameters()),
        readout=sum(v.numel() for v in net.head.parameters()),
        buffers=sum(v.numel() for v in net.buffers()),
        inventory=abc.COUNT,
        base=len(abc.BASES),
        accent=len(abc.ACCENTS),
    )
    if control:
        prior = s.read("flat", control)
        assert prior["initial"] == initial and prior["course"] == pin
        assert (
            prior["params"]["total"] - prior["params"]["readout"]
            == params["total"] - params["readout"]
        )
    tray = d.Tray.make("cuda")
    assert tray.sha == doc["atlas"]
    stream = torch.from_numpy(records.astype("<i8")).to(device="cuda")
    net.to("cuda", memory_format=torch.channels_last).train()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.001, betas=(0.9, 0.99), weight_decay=0.01, fused=True
    )
    first = stream[0]
    x = tray.draw(first, 1)
    assert x.equal(tray.draw(first, 1))
    cpu = x.cpu()
    first_hash = c.digest(cpu.numpy().tobytes())
    # The two heads produce exactly the same distribution on every frame initially.
    with torch.no_grad():
        example = net.eval()(x)
        assert torch.count_nonzero(example[..., 1:]) == 0
        assert (example[..., 0] - math.log(2 * (abc.COUNT - 1))).abs().max() < 1e-5
        initial_loss = float(loss(example, first[:, 1:]))
        net.train()
    if control:
        assert (
            prior["first_gpu"] == first_hash
            and abs(initial_loss - prior["initial_loss"]) < 1e-5
        )
    print("ready", mode, params, initial_loss, initial, first_hash, flush=True)
    ink = sha256()
    labels = sha256()
    log = []
    torch.cuda.synchronize()
    start = perf_counter()
    for step in range(1, d.STEPS + 1):
        row = stream[step - 1]
        x = tray.draw(row, step)
        target = row[:, 1:]
        ink.update(x.cpu().contiguous().numpy())
        labels.update(np.ascontiguousarray(records[step - 1, :, 1:]))
        optimizer.param_groups[0]["lr"] = lr = schedule(step)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            body = net.stem(x)
        # Head arithmetic, including both summands of each Parts score, is FP32.
        scores = net.head(body.float())
        objective = loss(scores, target)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        value, gradient = float(objective.detach()), float(norm)
        assert math.isfinite(value + gradient)
        log.append(dict(step=step, nll=value, lr=lr, gradient=gradient))
        if step == 1 or step % 512 == 0:
            print(
                mode,
                step,
                round(float(np.mean([v["nll"] for v in log[-512:]])), 5),
                round(perf_counter() - start, 3),
                flush=True,
            )
    torch.cuda.synchronize()
    duration = perf_counter() - start
    assert len(log) == d.STEPS and all(
        int(v["step"].item()) == d.STEPS for v in optimizer.state.values()
    )
    for v in net.state_dict().values():
        if not torch.isfinite(v).all():
            raise FloatingPointError("Nonfinite terminal state")
    terminal = stamp(net)
    common = dict(
        initial=initial,
        first_gpu=first_hash,
        course=pin,
        atlas=tray.sha,
        starts=doc["files"][d.COURSE],
        images=ink.hexdigest(),
        labels=labels.hexdigest(),
        steps=len(log),
        examples=d.STEPS * d.BATCH,
        exposures=d.STEPS * d.BATCH * d.LENGTH,
    )
    if control:
        assert all(prior[k] == v for k, v in common.items())
    state = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
    data = save(state)
    key = release(mode)
    dest = s.W / key
    progress = mode + ".jsonl.gz"
    files = {
        key: c.install(dest, lambda f: f.write(data)),
        progress: c.rows(s.W / progress, log),
    }
    readback = cpu_check(mode, net, cpu, first[:, 1:].cpu(), dest)
    assert stamp(net) == terminal
    detail = dict(
        seconds=duration,
        initial_loss=initial_loss,
        mean_nll=sum(v["nll"] for v in log) / len(log),
        first_block=sum(v["nll"] for v in log[:512]) / 512,
        last_block=sum(v["nll"] for v in log[-512:]) / 512,
        largest_gradient=max(v["gradient"] for v in log),
    )
    print("terminal", mode, detail, readback, flush=True)
    s.finish(
        mode,
        t,
        b,
        board=tick,
        params=params,
        files=files,
        terminal=terminal,
        readback=readback,
        bytes=len(data),
        previous=control,
        **detail,
        **common,
    )


if __name__ == "__main__":
    train(*sys.argv[1:])
