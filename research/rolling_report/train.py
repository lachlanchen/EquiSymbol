"""Fit both terminal report readers in a single serial GPU job."""

from collections import Counter
from math import ceil
import sys
from time import perf_counter
import torch
from safetensors.torch import save as freeze
from radial.ilm.tokens import lexicon
from equisymbol import amount_eye as eye
from . import data, study as s
from .study import c


def build(rows):
    """No prior amount or result enters the learned predictor."""
    paint = lexicon().alphabet.spelling
    sheets = eye.Pages()
    info = []
    counts = Counter()
    for item in rows:
        replies = []
        addresses = []
        for q, target in zip(item["questions"], item["reference"], strict=True):
            picture = paint.render(q.encode()).strip_labels()
            addresses.append(sheets.append(picture))
            sheets.window(addresses)
            labels = eye.amt.positives(replies, target)
            info.append((replies.copy(), target, labels))
            counts[
                "call" if labels == [0] else "one" if len(labels) == 1 else "several"
            ] += 1
            replies.append(str(target))
    accepted = torch.zeros(len(info), len(eye.amt.ACTIONS), dtype=torch.bool)
    for i, (_, _, labels) in enumerate(info):
        accepted[i, labels] = True
    px, grid, positions = sheets.build("cuda")
    digest = c.digest(
        px.cpu().numpy().tobytes()
        + grid.cpu().numpy().tobytes()
        + positions.cpu().numpy().tobytes()
    )
    return (
        (px, grid, positions, accepted.to("cuda")),
        info,
        dict(
            pictures=len(info),
            visible_tiles=len(px) - 1,
            bank=digest,
            length=grid.size(1),
            labels=dict(counts),
        ),
    )


def calibrate(probs, info):
    rows = []
    for threshold in eye.LEVELS:
        accepted = hits = lucky = 0
        for vector, (history, target, labels) in zip(probs, info, strict=True):
            if len(history) < 2:
                continue
            choice = eye.select(vector, history, threshold)
            p = choice["program"]
            if p is not None:
                accepted += 1
                correct = eye.amt.good(p["result"], target)
                assert correct == (choice["action"] in labels)
                hits += correct
                lucky += correct and len(labels) > 1
        passed = accepted >= 64 and 100 * hits >= 95 * accepted
        rows.append(
            dict(
                threshold=threshold,
                attempts=accepted,
                hits=hits,
                multiple=lucky,
                passed=passed,
            )
        )
    pick = next((r for r in rows if r["passed"]), None)
    return dict(
        qualified=bool(pick), threshold=(pick or rows[-1])["threshold"], trials=rows
    )


def train(mode, train, calibration, examples):
    t = perf_counter()
    torch.manual_seed(s.TRAIN_SEED)
    g = torch.Generator().manual_seed(s.TRAIN_SEED)
    net = eye.Reader().to("cuda")
    optim = torch.optim.AdamW(
        net.parameters(), lr=0.0015, weight_decay=0.02, fused=True
    )
    px, grid, positions, target = train
    size = len(positions)
    batches = ceil(size / s.BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=0.0015,
        total_steps=s.EPOCHS * batches,
        pct_start=0.08,
        div_factor=12,
        final_div_factor=3,
        cycle_momentum=False,
    )
    history = []
    current = mode == "current"
    for epoch in range(s.EPOCHS):
        order = torch.randperm(size, generator=g).to("cuda")
        stats = torch.zeros(2, dtype=torch.float64, device="cuda")
        for take in order.split(s.BATCH):
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ans = net(px, grid, positions[take], current=current)
            labels = target[take]
            loss = eye.loss(ans, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
            sched.step()
            with torch.no_grad():
                stats[0] += len(take) * loss.detach()
                stats[1] += labels.gather(1, ans.argmax(-1, keepdim=True)).sum()
        assert torch.isfinite(stats).all()
        nll, hits = stats.tolist()
        history.append(dict(epoch=epoch + 1, nats=nll / size, top=int(hits)))
        if epoch in (0, 5, 11, 17, s.EPOCHS - 1):
            print(mode, history[-1], flush=True)
        assert torch.cuda.max_memory_allocated() < 22.6 * (1 << 30)
    net.eval()
    digest = c.install(
        s.holds(mode),
        lambda stream: stream.write(
            freeze({k: v.cpu() for k, v in net.state_dict().items()})
        ),
    )
    with torch.inference_mode():
        px, grid, positions, _ = calibration
        logits = torch.cat(
            [
                net(px, grid, x, current=current).float().cpu()
                for x in positions.split(128)
            ]
        )
        assert torch.isfinite(logits).all()
        estimated = logits.softmax(-1)
        policy = calibrate(estimated, examples)
        check = eye.Eye.load(s.holds(mode), digest, mode, policy["threshold"], "cuda")
        first = check.model(px, grid, positions[:128], current=current)
        assert torch.equal(logits[:128], first.cpu())
        print(mode, policy["qualified"], policy["threshold"], flush=True)
    return dict(
        policy=policy,
        seconds=perf_counter() - t,
        weights=digest,
        bytes=s.holds(mode).stat().st_size,
        steps=batches * s.EPOCHS,
        history=history,
        parameters=sum(p.numel() for p in net.parameters()),
    )


def main(pin):
    t, b = s.begin(
        "train",
        s.file("panel"),
        s.ROOT / "data.py",
        s.ROOT / "train.py",
        s.CAMERA,
        "equisymbol/amount_calculation.py",
        "radial/ilm/tokens.py",
        "radial/stream_actions.py",
        "radial/stream_folio.py",
    )
    panel = s.read("panel", pin)
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    fit, held = data.train_parts()
    trainset, _, tr = build(fit)
    calset, info, valid = build(held)
    print("supervision", tr, valid, flush=True)
    assert (
        tr["pictures"] == panel["fit"]["turns"]
        and valid["pictures"] == panel["calibration"]["turns"]
    )
    models = {k: train(k, trainset, calset, info) for k in s.STOCK}
    assert models["current"]["parameters"] == models["context"]["parameters"]
    assert torch.cuda.max_memory_allocated() < 22.6 * (1 << 30)
    s.end(
        "train",
        t,
        b,
        models=models,
        seed=s.TRAIN_SEED,
        epochs=s.EPOCHS,
        batch=s.BATCH,
        panel=pin,
        fit=tr,
        calibration=valid,
        board=torch.cuda.get_device_name(),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
