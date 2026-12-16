"""Question camera. One complete fit from measured lines, with no evaluation input."""

from hashlib import sha256
import os
import sys
from time import perf_counter

import numpy as np
import torch

from equisymbol import visual_anchors as net
from equisymbol.optics import press as alphabet
from radial.ilm.paper import BookInput
from radial.stream_thumbnail import Thumbnail
from research.line_eye import material, train as original
from research.glyph_law.inputs import bounds
from research.answer_prediction import train as answers
from research.stream_legend import sha, read, write
from .objective import criterion, report, METRICS


PROTOCOL = "aabc308975c8b27fcf6dd79538936428ed261bceeed9e450a6135687fa4dac87"
PUBLIC = answers.PUBLIC / "anchors"
PRIVATE = answers.PRIVATE / "anchors"
FIT = PUBLIC / "fit.json"
WEIGHTS = PUBLIC / "camera.safetensors"
SCHEDULE = original.EPOCHS * (original.N // original.BATCH)
CODE = sorted(
    set(
        [
            *original.BIND,
            "research/glyph_law/inputs.py",
            "research/visual_anchors/objective.py",
            "research/visual_anchors/train.py",
            "equisymbol/visual_anchors.py",
            "equisymbol/lines.py",
            "equisymbol/scene.py",
            "radial/stream_thumbnail.py",
            "radial/stream_thumbnail.cpp",
            "radial/stream_folio.py",
            "radial/stream_reading_pixels.py",
            "radial/stream_atlas.py",
            "radial/stream_typebank.py",
            "radial/ilm/line_boxes.py",
        ]
    )
)


def bindings(protocol):
    if not __debug__ or protocol != PROTOCOL or sha(PUBLIC / "protocol.md") != protocol:
        raise ValueError("Expected the registered question camera")
    assert (
        sha(PUBLIC / "learning.md") == "a59b0072d9ca9e84aa9d7dc1e1fd9b3c0b7e61e36f2a185771448273e6ad524d"
    )
    assert original.N % original.BATCH == 0 and SCHEDULE == 11550
    assert material.KEYS == 28533 and sha(material.PLATE) == material.TILES
    assert sha(material.MATERIAL) == original.TRAIN
    return dict(
        protocol=protocol,
        press=original.TRAIN,
        reference=original.REF,
        manifest=material.TILES,
        epochs=original.EPOCHS,
        batch=original.BATCH,
        seed=original.SEED,
        code={f: sha(f) for f in CODE},
    )


def templates(device):
    book = alphabet()
    assert book.fingerprint == original.REF and len(book) == material.KEYS
    cells = BookInput("trained").stream(" ").blind().cells + book.cells
    table = Thumbnail(compiled=True)(cells)
    assert table.shape == (28534, 256) and not table[0].any()
    # Collapse exactly indistinguishable measured targets, including blank aliases.
    unique, ix = np.unique(table, axis=0, return_inverse=True)
    ix = ix.reshape(-1)
    assert ix[0] == 0 and np.array_equal(unique[ix], table)
    change = np.concatenate((np.zeros(1, np.int32), ix.astype(np.int32) + 1))
    return (
        torch.as_tensor(unique, device=device, dtype=torch.float32) / 255,
        torch.as_tensor(change, device=device),
        dict(
            templates=sha256(table.tobytes()).hexdigest(),
            rows=len(cells),
            distinct=len(unique),
            aliases=int(len(table) - len(unique)),
            blank=int((ix == 0).sum()),
        ),
    )


def guard(t):
    x = original.resources(t)
    assert x["wall_seconds"] < 5400 and x["allocated"] < 19 * 2**30
    assert x["cgroup_peak"] <= 20 * 2**30 and not x["swap"]
    return x


def package(model, path):
    model = model.eval().requires_grad_(False)
    values = model.state_dict()
    assert all(torch.isfinite(z).all() for z in values.values())
    raw = original.state(model)
    digest = sha256(raw).hexdigest()
    tmp = path.with_suffix(".part")
    with tmp.open("xb") as f:
        f.write(raw)
    replay = net.load(tmp, checksum=digest)
    assert all(torch.equal(v.cpu(), replay.state_dict()[k]) for k, v in values.items())
    tmp.rename(path)
    assert sha(path) == digest
    return dict(
        weights=digest,
        bytes=len(raw),
        parameters=sum(p.numel() for p in model.parameters()),
        buffers=sum(v.numel() for v in model.buffers()),
    )


def load(pin, device="cpu"):
    if not __debug__ or sha(FIT) != pin:
        raise ValueError("Need authenticated camera")
    doc = read(FIT)
    assert doc["bindings"] == bindings(PROTOCOL)
    assert doc["steps"] == SCHEDULE and doc["parameters"] == net.PARAMETERS
    assert len(doc["history"]) == original.EPOCHS and doc["history"][-1]["steps"] == SCHEDULE
    return net.QuestionCamera.load(WEIGHTS, checksum=doc["weights"], device=device)


def train(protocol):
    start = perf_counter()
    bounds(20, True)
    if FIT.exists() or WEIGHTS.exists():
        raise FileExistsError(FIT)
    b = bindings(protocol)
    meta = material.verify(original.TRAIN)
    assert meta["rows"] == original.N
    with original.job(0.68) as gpu:
        assert gpu.world == 1
        before = original.energy(gpu.gpus)
        device = gpu.device
        images, labels, centers = original.training_pixels(device)
        table, changes, info = templates(device)
        mapped = changes[labels]
        pictures = images, mapped, centers
        info["different_addresses"] = int((mapped != labels).sum())
        info["ink_becomes_space"] = int(((labels > 1) & (mapped == 1)).sum())
        assert (labels > 0).equal(mapped > 0)
        torch.manual_seed(original.SEED)
        model = net.Camera().to(device=device, memory_format=torch.channels_last)
        params = sum(p.numel() for p in model.parameters())
        state = sum(p.numel() for p in model.buffers())
        assert params == 18870 and state == 650 and params + state + answers.COUNT <= 405661
        initial = sha256(original.state(model)).hexdigest()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.003, betas=(0.9, 0.98), weight_decay=0.02, fused=True
        )
        rng = torch.Generator(device=device).manual_seed(original.SEED + 31)
        n = original.N // original.BATCH
        history = []
        torch.cuda.synchronize()
        ready = prev = perf_counter()
        print("start", params, initial, info, guard(start), flush=True)
        step = 0
        for epoch in range(original.EPOCHS):
            order = np.random.Generator(np.random.PCG64(original.SEED + epoch)).permutation(original.N)
            rows = torch.as_tensor(order, device=device).view(n, original.BATCH)
            tally = torch.zeros(len(METRICS), dtype=torch.float64, device=device)
            norms = torch.zeros(n, device=device)
            for j in range(n):
                pack = [z.index_select(0, rows[j]) for z in pictures]
                lr = original.rate(step, SCHEDULE)
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, record = criterion(model, pack, rng, table)
                loss.backward()
                norms[j] = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 3.0, foreach=True, error_if_nonfinite=True
                )
                optimizer.step()
                step += 1
                tally += record
            assert torch.isfinite(tally).all() and torch.isfinite(norms).all()
            data = report(tally, n)
            assert data["shown"] + data["hidden"] == original.LENGTH
            end = perf_counter()
            item = dict(
                epoch=epoch + 1,
                steps=step,
                seconds=end - prev,
                order=sha256(order.tobytes()).hexdigest(),
                rng=sha256(rng.get_state().cpu().numpy().tobytes()).hexdigest(),
                learning_rate=lr,
                gradient_max=float(norms.max()),
                clipped=int((norms > 3.0).sum()),
                training=data,
            )
            history.append(item)
            print("epoch", item["epoch"], step, round(end - prev, 2), data, flush=True)
            prev = end
            guard(start)
        assert step == SCHEDULE and all(int(z["step"].item()) == step for z in optimizer.state.values())
        assert len(optimizer.state) == len(list(model.parameters()))
        result = package(model, WEIGHTS)
        torch.cuda.synchronize()
        assert b == bindings(protocol)
        result.update(
            bindings=b,
            initial=initial,
            templates=info,
            steps=step,
            history=history,
            seconds_training=prev - ready,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            invocation=os.environ.get("INVOCATION_ID"),
            board=[before, original.energy(gpu.gpus)],
            cost=guard(start),
        )
        write(FIT, result)
        print(sha(FIT), result["cost"], flush=True)


if __name__ == "__main__":
    train(*sys.argv[1:])
