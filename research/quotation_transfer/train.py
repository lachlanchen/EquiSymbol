"""Fit matched readers with different presentations of the same 2,573 replies."""

import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from safetensors.torch import save

from equisymbol import answer_ink as ink
from research.print_reading import closure
from research.visible_answer import train as original
from research.visible_answer.supervision import targets
from research.visual_dialogue import common as c, responses

from . import press

OUT = c.BASE / "quotation-transfer"
DATA = c.HOME / "quotation-transfer"
WEIGHTS = Path("models/glyph-stream/quotation-transfer")
HERE = Path("research/quotation_transfer")
OLD = "visible-answer"
TREATMENTS = ("prints", "predict")


def start():
    tick = c.start()
    assert int(c.cost(tick)["memory.max"]) <= 8 << 30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return tick


def phase(index):
    return int(c.digest(f"quotation-transfer/{index}"), 16) % len(press.TEACH)


def load_control(plan, inputs):
    c.check(OUT / "protocol.md", plan)
    data = c.read(OUT / "inputs.json", inputs)
    h = data[OLD + "/training.json"]
    old = c.read(original.REPORT, h)
    c.verify(old["bindings"])
    fit = c.read(original.WEIGHTS / "fit.json", old["fit"])
    assert fit["data"] == old["data"] and fit["files"] == old["files"]
    assert (
        fit["seed"] == original.SEED == 1200407
        and fit["epochs"] == original.EPOCHS == 20
    )
    net = ink.Reader.load(expected=old["fit"])
    return net, old, fit, data


def hidden(net, x, keep):
    h = net.eye(x)
    for block in net.blocks:
        h = block(h, keep.unsqueeze(-1))
    return h


def project(net, all_data, keep):
    with torch.no_grad():
        state = hidden(net, all_data[:, 0], keep)
        assert torch.equal(net.read(state), net(all_data[:, 0], keep))
        return state


def penalty(h, target, keep):
    # Do not count longer replies more often.
    return (((h - target).square().mean(-1) * keep).sum(1) / keep.sum(1)).mean()


def teaching(old, data):
    freeze = c.read(
        original.PREVIOUS / "freeze-fit.json", data["print-reading/freeze-fit.json"]
    )
    c.verify(freeze["bindings"])
    camera = c.read(original.PREVIOUS / "camera-fit.json", freeze["camera"])
    spec = c.read(original.PREVIOUS / "selection.json", camera["inputs"])
    keys = {
        x["id"]: x["answer"]
        for x in c.consume(original.DATA / "fit.keys.jsonl.gz", spec["keys"]["fit"])
    }
    assert len(keys) == 576 and all(k.startswith("fit/") for k in keys)
    plates = press.Press(press.TEACH)
    trace = []
    rows = []
    for arm in ("photo", "marks", "together"):
        page, home = closure.files("fit", arm, freeze["outputs"][arm])
        assert page["camera"] == freeze["camera"]
        seen = set()
        tested = set()
        with ZipFile(home / "outputs.zip") as z:
            for r in c.consume(
                home / "answers.jsonl.gz", page["files"]["answers.jsonl.gz"]
            ):
                q = r["id"]
                assert (q, r["view"]) not in tested and q.split("/")[1] == r["group"]
                tested.add((q, r["view"]))
                v = responses.replay(z, r, seen)
                if not v.complete:
                    continue
                spans = targets(v.text, r["group"], keys[q])
                if not spans:
                    continue
                s = v.displayed.ink
                assert s == s.strip_labels() and len(s) == len(v.text)
                views = torch.stack(
                    [ink.samples(plates.print(k, s, v.text)) for k in press.TEACH]
                )
                assert torch.equal(
                    views[0, :, ink.AREA :].expand_as(views[:, :, ink.AREA :]),
                    views[:, :, ink.AREA :],
                )
                rows.append((views, spans, phase(len(trace))))
                trace.append((arm, q, r["view"], r["packet"], spans))
            assert {h + ".eqg" for h in seen} == set(z.namelist())
            assert tested == {(q, k) for q in keys for k in ("plain", "second")}
        print(arm, len(rows), flush=True)
    assert c.digest(c.orjson.dumps(trace)) == old["data"]["ordered"]
    assert len(rows) == old["data"]["n"] == 2573
    rows.sort(key=lambda r: r[0].shape[1])
    batches = []
    while rows:
        current = rows[:32]
        del rows[:32]
        xs, mask, ids = original.batch([(x[0], t) for x, t, _ in current])
        all_data = torch.stack(
            [
                torch.nn.utils.rnn.pad_sequence(
                    [x[i] for x, t, p in current], batch_first=True
                )
                for i in range(5)
            ],
            1,
        )
        assert torch.equal(xs, all_data[:, 0])
        batches.append((all_data, mask, ids, torch.tensor([p for x, t, p in current])))
    info = dict(cells=plates.counts, ordered=old["data"]["ordered"], rows=len(trace))
    assert len(batches) == 81
    assert {sum(v.values()) for v in plates.counts.values()} == {213286}
    return batches, info


def learn(batches, teacher, reps):
    torch.manual_seed(original.SEED)
    rng = np.random.default_rng(original.SEED)
    net = ink.Reader()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    initial = c.digest(save(net.state_dict()))
    n = 0
    history = []
    order = []
    for epoch in range(original.EPOCHS):
        stats = np.zeros(3)
        for i in rng.permutation(len(batches)):
            x, mask, ids, offset = batches[i]
            choice = (offset + epoch) % 5
            obs = x[torch.arange(len(x)), choice]
            order.append((int(i), choice.tolist()))
            opt.param_groups[0]["lr"] = 0.0002 + 0.0009 * (
                1 + math.cos(math.pi * n / (len(batches) * original.EPOCHS - 1))
            )
            opt.zero_grad(set_to_none=True)
            state = hidden(net, obs, mask)
            nll = ink.nll(net.read(state), mask, ids)
            loss = nll
            extra = 0
            if teacher:
                side = penalty(state, reps[i], mask)
                extra = float(side.detach())
                loss = nll + 0.5 * side
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            n += 1
            stats += [len(x), len(x) * float(nll.detach()), len(x) * extra]
        assert stats[0] == 2573
        history.append(
            dict(nll=stats[1] / stats[0], mse=stats[2] / stats[0] if teacher else None)
        )
        if (epoch + 1) % 5 == 0:
            print(
                "predict" if teacher else "prints",
                epoch + 1,
                n,
                history[-1],
                flush=True,
            )
    return net.eval().requires_grad_(False), dict(
        initial=initial,
        order=c.digest(c.orjson.dumps(order)),
        updates=n,
        history=history,
        parameters=sum(p.numel() for p in net.parameters()),
        exposures=int(stats[0]) * original.EPOCHS,
    )


def fit(plan, inputs):
    tick = start()
    if WEIGHTS.exists() or (OUT / "fit.json").exists():
        raise FileExistsError(WEIGHTS)
    teacher, old, fit0, data = load_control(plan, inputs)
    info = press.provenance(True)
    bindings = c.pins(
        [HERE / k for k in ("__init__.py", "press.py", "train.py")]
        + [
            OUT / "inputs.json",
            OUT / "protocol.md",
            original.REPORT,
            original.WEIGHTS / "fit.json",
            Path("research/visible_answer/independent.py"),
            Path("equisymbol/answer_ink.py"),
        ]
    )
    bindings.update(info["fonts"])
    batches, summary = teaching(old, data)
    prep = c.cost(tick)
    t = c.timeline()
    with torch.no_grad():
        vec = [project(teacher, x, m) for x, m, _, _ in batches]
    base = c.cost(t)
    files = {}
    histories = {}
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=WEIGHTS.parent) as tmp:
        home = Path(tmp) / "candidate"
        for k in TREATMENTS:
            t = c.timeline()
            net, log = learn(batches, k == "predict", vec if k == "predict" else None)
            for attr in ("initial", "exposures", "updates", "parameters"):
                assert log[attr] == fit0["logs"]["visual"][attr], attr
            folder = home / k
            folder.mkdir(parents=True)
            raw = save(net.state_dict())
            name = "visual.safetensors"
            (folder / name).write_bytes(raw)
            pin = c.save(
                folder / "fit.json",
                dict(
                    variant=k,
                    files={name: c.digest(raw)},
                    log=log,
                    bindings=bindings,
                    plan=plan,
                    inputs=inputs,
                    original=old["fit"],
                    seed=original.SEED,
                    epochs=original.EPOCHS,
                ),
            )
            check = ink.Reader.load(folder, expected=pin)
            for batch in (batches[0], batches[-1]):
                x, m = batch[:2]
                for j in range(5):
                    assert torch.equal(check(x[:, j], m), net(x[:, j], m))
            files[k] = pin
            histories[k] = dict(**log, bytes=len(raw), cost=c.cost(t))
        assert histories["prints"]["order"] == histories["predict"]["order"]
        c.verify(bindings)
        home.rename(WEIGHTS)
    print(
        c.save(
            OUT / "fit.json",
            dict(
                bindings=bindings,
                control=old["fit"],
                plan=plan,
                inputs=inputs,
                data=summary,
                appearances=info,
                prepare=prep,
                teacher=base,
                states=files,
                logs=histories,
                cost=c.cost(tick),
            ),
        )
    )


if __name__ == "__main__":
    fit(*sys.argv[1:])
