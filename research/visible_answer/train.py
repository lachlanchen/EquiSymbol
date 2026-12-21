"""Train both answer readers on the same marked historical teaching replies."""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import math
import sys

import numpy as np
import torch
from safetensors.torch import save

from equisymbol import answer_ink as ink
from research.print_reading import closure
from research.visual_dialogue import common as c, responses
from .supervision import targets

PREVIOUS = c.BASE / "print-reading"
DATA = c.HOME / "print-reading"
HERE = c.BASE / "visible-answer"
WEIGHTS = Path("models/glyph-stream/visible-answer")
SOURCE = Path("research/visible_answer")
REPORT = HERE / "training.json"
SEED = 1200407
EPOCHS = 20


def teaching(recipe, sealed):
    binding = c.pins(
        [SOURCE / f for f in ("__init__.py", "train.py", "supervision.py")]
        + [
            Path("equisymbol/answer_ink.py"),
            Path("radial/stream_folio.py"),
            Path("research/visual_dialogue/responses.py"),
            Path("research/print_reading/closure.py"),
        ]
    )
    c.check(HERE / "protocol.md", recipe)
    bind = PREVIOUS / "freeze-fit.json"
    old = c.read(bind, sealed)
    assert old["stage"] == "fit" and set(old["outputs"]) == {
        "photo",
        "marks",
        "together",
    }
    c.verify(old["bindings"])
    cam = c.read(PREVIOUS / "camera-fit.json", old["camera"])
    assert cam["stage"] == "fit"
    spec = c.read(PREVIOUS / "selection.json", cam["inputs"])
    material = list(c.consume(DATA / "fit.keys.jsonl.gz", spec["keys"]["fit"]))
    key = {v["id"]: v["answer"] for v in material}
    assert len(key) == len(material) == 576 and all(k.startswith("fit/") for k in key)
    binding.update(
        {
            str(bind): sealed,
            str(HERE / "protocol.md"): recipe,
            str(PREVIOUS / "selection.json"): cam["inputs"],
        }
    )
    table = defaultdict(Counter)
    examples = []
    errors = set()
    sources = set()
    packets = set()
    checks = []
    for arm in ("photo", "marks", "together"):
        meta, work = closure.files("fit", arm, old["outputs"][arm])
        assert meta["camera"] == old["camera"]
        binding[str(PREVIOUS / "answers/fit" / (arm + ".json"))] = old["outputs"][arm]
        seen = set()
        with ZipFile(work / "outputs.zip") as archive:
            stamps = set()
            for r in c.consume(
                work / "answers.jsonl.gz", meta["files"]["answers.jsonl.gz"]
            ):
                q = r["id"]
                group = r["group"]
                truth = key[q]
                assert q.split("/")[1] == group and (q, r["view"]) not in stamps
                stamps.add((q, r["view"]))
                v = responses.replay(archive, r, seen)
                item = table[group]
                item["attempted"] += 1
                if not v.complete:
                    item["incomplete"] += 1
                    continue
                text = v.text
                line = v.displayed.ink
                assert len(text) == len(line) and line == line.strip_labels()
                ids = targets(text, group, truth)
                if not ids:
                    item["no_occurrence"] += 1
                    continue
                assert len(ids) == len(set(ids)) and all(
                    0 <= a < b <= len(line) for a, b in ids
                )
                item["retained"] += 1
                item["occurrences"] += len(ids)
                item["multiple"] += int(len(ids) > 1)
                item["whole"] += int((0, len(line)) in ids)
                item["cells"] += len(line)
                checks.append((arm, r["id"], r["view"], r["packet"], ids))
                examples.append((ink.samples(line), ids))
                sources.add(q)
                packets.add(r["packet"])
                if len(ids) > 1:
                    errors.add(q)
            assert {h + ".eqg" for h in seen} == set(archive.namelist())
            assert stamps == {(k, t) for k in key for t in ("plain", "second")}
        print(arm, len(examples), "cumulative", flush=True)
    assert (
        len(examples) == len(checks)
        and sum(x["attempted"] for x in table.values()) == 3456
    )
    return (
        sorted(examples, key=lambda x: len(x[0])),
        binding,
        dict(
            problem_count=len(sources),
            multiple_in_any=len(errors),
            n=len(examples),
            distinct_replies=len(packets),
            repeated=len(examples) - len(packets),
            groups=table,
            ordered=c.digest(c.orjson.dumps(checks)),
        ),
    )


def batch(cases):
    x, accepted = zip(*cases)
    lengths = torch.tensor([len(s) for s in x])
    data = torch.nn.utils.rnn.pad_sequence(x, batch_first=True)
    mask = torch.arange(data.shape[1])[None, :] < lengths[:, None]
    spans = torch.tensor([(i, a, b) for i, yes in enumerate(accepted) for a, b in yes])
    return data, mask, spans


def learn(batches, control):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    reader = ink.Reader(position_only=control)
    opt = torch.optim.AdamW(reader.parameters(), lr=0.002, weight_decay=0.01)
    state = c.digest(save(reader.state_dict()))
    updates = 0
    history = []
    for epoch in range(EPOCHS):
        tot = 0
        samples = 0
        for i in rng.permutation(len(batches)):
            lr = 0.0002 + 0.0009 * (
                1 + math.cos(math.pi * updates / (len(batches) * EPOCHS - 1))
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            data, mask, indices = batches[i]
            scores = reader(data, mask)
            loss = ink.nll(scores, mask, indices)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                reader.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            updates += 1
            samples += len(data)
            tot += float(loss.detach()) * len(data)
        history.append(tot / samples)
        if (epoch + 1) % 5 == 0:
            print(
                "position" if control else "visual", epoch + 1, history[-1], flush=True
            )
    return reader.eval().requires_grad_(False), dict(
        initial=state,
        updates=updates,
        loss=history,
        parameters=sum(a.numel() for a in reader.parameters()),
        exposures=samples * EPOCHS,
    )


def fit(recipe, closed):
    tick = c.start()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if WEIGHTS.exists() or REPORT.exists():
        raise FileExistsError(WEIGHTS)
    data, pins, info = teaching(recipe, closed)
    batches = [batch(data[k : k + 32]) for k in range(0, len(data), 32)]
    ready = c.cost(tick)
    assert batches
    WEIGHTS.parent.mkdir(exist_ok=True, parents=True)
    logs = {}
    files = {}
    with TemporaryDirectory(dir=WEIGHTS.parent) as tmp:
        folder = Path(tmp) / "snapshot"
        folder.mkdir()
        memory = {}
        for k in ("visual", "position"):
            local = c.timeline()
            m, stats = learn(batches, k == "position")
            content = save(m.state_dict())
            f = k + ".safetensors"
            (folder / f).write_bytes(content)
            memory[k] = m
            files[f] = c.digest(content)
            logs[k] = dict(**stats, bytes=len(content), cost=c.cost(local))
        assert logs["visual"]["initial"] == logs["position"]["initial"]
        digest = c.save(
            folder / "fit.json",
            dict(
                bindings=pins,
                files=files,
                logs=logs,
                data=info,
                seed=SEED,
                epochs=EPOCHS,
                preparation=ready,
            ),
        )
        for k, net in memory.items():
            check = ink.Reader.load(
                folder, position_only=k == "position", expected=digest
            )
            for x, mask, _ in (batches[0], batches[-1]):
                assert torch.equal(check(x, mask), net(x, mask))
        c.verify(pins)
        folder.rename(WEIGHTS)
    print(
        c.save(
            REPORT,
            dict(bindings=pins, fit=digest, files=files, data=info, cost=c.cost(tick)),
        )
    )


if __name__ == "__main__":
    fit(*sys.argv[1:])
