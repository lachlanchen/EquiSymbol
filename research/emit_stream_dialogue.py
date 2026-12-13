"""Free replies from complete visible questions, pictures and actually returned articles.
Never open reference answers here. Generation consumes codes recovered through the wire.
"""

from __future__ import annotations
from collections import Counter
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from radial.stream_atlas import normalize, luminance, features
from radial.stream_codec import END, V
from radial.stream_dialogue_camera import Camera
from radial.stream_dialogue_language import language_only
from radial.stream_foreign_decode import Decoder, Request, STOPS, FIRST, CONTEXT
from radial.stream_local_words import Bound
from radial.stream_mix_decode import Prompt
from research import emit_stream_dialogue_lookup as lookup
from research import emit_stream_foreign as compare
from research import stream_foreign_panel as foreign
from research import stream_foreign_extension as repeat
from research import stream_dialogue_inputs as sheets
from research import train_stream_dialogue_writer as fit
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows

TITLES = foreign.PANEL
REUSE = "a7ae6b82b85d75fcd05763ea6113da92139bcdc2099956eb0e61ddac6d3d8e5a"
COMPLETE = "c613246843afda988324b399c5ccf19c05e1973e8d5d30ce187e6ab2a3de682f"
ARMS = ("native", *fit.VARIANTS)
DIRECTORY = fit.LOCAL / "emissions"
SEAL = fit.OUT / "freeze.json"
PADDING = 12288
BATCH = 24
FILES = [
    "radial/stream_" + k + ".py"
    for k in (
        "dialogue_language",
        "illustrate",
        "mix_decode",
        "dialogue_writer",
        "dialogue_camera",
        "foreign_decode",
        "foreign_words",
        "local_words",
        "tape",
        "factor_code",
        "atlas",
        "partner",
        "actions",
        "folio",
        "codec",
    )
]
FILES += [
    "research/" + k + ".py"
    for k in (
        "stream_foreign_extension",
        "stream_foreign_panel",
        "stream_interleaved_panel",
        "emit_stream_foreign",
        "stream_foreign_material",
        "stream_foreign_features",
        "stream_dialogue_features",
        "train_stream_dialogue_writer",
        "emit_stream_dialogue",
        "stream_exam_kit",
    )
]


def signatures():
    if sha(TITLES) != REUSE or sha(repeat.ROSTER) != COMPLETE:
        raise ValueError("Changed visual test reservation")
    return lookup.bindings() | {str(k): sha(k) for k in FILES + [TITLES, repeat.ROSTER]}


def tests():
    # In the original build the three task families are contiguous. No
    # reading of task, variant, answer or class labels from the private key.
    info, panel, old = repeat.sources(COMPLETE)
    selected = read(foreign.REQUESTS)
    full = sorted(old["reuse"] + old["extend"])
    assert full == list(range(3920))
    # One row for each different hand. Retain all selected bilingual paragraph rows.
    n = sum(n for s, n in info["counts"]["requests"].items() if "-" in s)
    same = [idx for idx in selected if idx >= panel["n"] - 1600]
    assert len(same) == n == 1024 and len(set(same)) == n
    return panel, full[::4] + same


def locations(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected model")
    return fit.OUT / ("emit-" + arm + ".json"), DIRECTORY / arm


def pages(roster, visits, arm):
    primary = 3 * len(visits)
    ids = set(range(primary))
    for v in visits:
        for role in lookup.SOURCES if arm == "native" else ("common",):
            where = v[role]["projection"]
            if where is not None:
                ids.add(where)
    return sorted(ids)


def recover(native, roster, plan):
    """Open each unique source, identify its originals from bytes only."""
    index = {}
    cells = []
    done = {}
    for key in plan:
        src = roster[key]
        mark = src["article"]
        if mark not in done:
            base = sheets.FOLDER if src["layout"] in sheets.LAYOUTS else lookup.FOLDER
            surface = lookup.restore(native, base, mark)
            visible = []
            for g in surface.cells:
                if g.text is None and g.digest not in visible:
                    visible.append(g.digest)
                    if g.digest not in index:
                        index[g.digest] = len(cells)
                        cells.append(g)
                    elif cells[index[g.digest]].rgba != g.rgba:
                        raise ValueError("Address alias")
            done[mark] = visible
        if done[mark] != src["bank"]:
            raise ValueError("Missing drawing from display")
    return index, cells


def requests(roster, plan, index, arm):
    code = "direct" if arm == "small" else arm
    return [Bound(tuple(roster[i][code]), (), tuple(index[k] for k in roster[i]["bank"])) for i in plan]


def groups(prompts, cap, length):
    """Do not shorten a short sample because a long sample shares a batch."""
    records = []
    for i, p in enumerate(prompts):
        if p is None or len(p.prompt) > cap:
            continue
        if p.target or not p.prompt:
            raise ValueError("Invalid request")
        width = len(p.prompt)
        records.append((bool(p.objects), min(length, cap - width + 1), width, i))
    todo = []
    tag = None
    for pictures, requested, width, i in sorted(records):
        if todo and (
            tag != (pictures, requested)
            or len(todo) >= BATCH
            or (len(todo) + 1) * (width + requested) > PADDING
        ):
            yield tag[1], todo
            todo = []
        tag = (pictures, requested)
        todo.append(i)
    if todo:
        yield tag[1], todo


class Feedback:
    def __init__(self, joint):
        self.joint = joint
        self.steps = 0
        self.images = 0
        self.transport = 0

    def __call__(self, t, choices, ended):
        ids, _ = self.joint.code.pass_through(choices.tolist())
        self.images += sum(k >= self.joint.start for k in ids)
        self.steps += len(ids) - int(ended.sum())
        self.transport += len(ids)
        return choices.new_tensor(ids)


def emit(engine, joint, vector, prompts, indices, *, native=False, hide=False, length=256):
    assert len(prompts) == len(indices)
    t = time.perf_counter()
    wire = Feedback(joint)
    cap = engine.network.cfg.context if native else CONTEXT
    assert joint.start == (V if native else FIRST)
    stops = (END,) if native else STOPS
    answers = []
    counts = Counter()
    for i, p in zip(indices, prompts, strict=True):
        r = dict(id=i, prompt=compare.fingerprint(joint.code, p), length=len(p.prompt) if p else None)
        if p is None or len(p.prompt) > cap:
            r.update(actions=(), stop="capacity")
            counts["capacity"] += 1
        answers.append(r)
    for n, (limit, batch) in enumerate(groups(prompts, cap, length), 1):
        b = [prompts[j] for j in batch]
        if native:
            prompt = Prompt.from_bound(b, "cuda", vector if b[0].objects else None)
            decoder = engine.module.decoder(engine.network, engine.table, prompt)
        else:
            decoder = engine
            prompt = Request.batch(b, vector, "cuda")
        values = decoder.generate(prompt, limit=limit, hide=hide, field=True, wire=wire)
        for j, v in zip(batch, values, strict=True):
            assert "actions" not in answers[j] and not any(k in stops for k in v[:-1])
            assert 0 < len(v) <= limit and (v[-1] in stops or len(v) == limit)
            status = "eos" if v[-1] in stops else "cap"
            counts[status] += 1
            answers[j].update(actions=v, stop=status)
        counts["batches"] += 1
        if n % 20 == 0:
            print("batches", n, wire.steps, round(time.perf_counter() - t, 2), flush=True)
    torch.cuda.synchronize()
    assert wire.steps == sum(len(r["actions"]) for r in answers)
    assert wire.images == sum(k >= joint.start for r in answers for k in r["actions"])
    assert sum(counts[s] for s in ("eos", "cap", "capacity")) == len(prompts)
    return answers, dict(
        n=len(answers),
        seconds=time.perf_counter() - t,
        feedback=wire.steps,
        picture_actions=wire.images,
        wire_with_padding=wire.transport,
        **counts,
    )


def turn(arm, pin):
    before = time.perf_counter()
    native, other = compare.lexicons()
    if arm == "native":
        agent, card = lookup.Model.load(lookup.ONE, device="cuda", expected=lookup.BASE)
        old = lookup.Illustrator.attach(agent, card, lookup.CHOICE)
        assert old.arm == "pointer" and native.vocab == agent.joint.vocab

        def eyes(x):
            return features(old.reader.model, x, old.reader.views, 256)

        engine = old
        parts = dict(
            language=sum(p.numel() for p in old.network.parameters()),
            visual=0,
            adapter=old.module.learned,
            eyes=fit.view.count(old.reader.model),
        )
    else:
        net = None if arm == "small" else fit.prior.frozen()
        language = language_only() if net is None else net.model.language_model
        adapter, meta = fit.restore(arm, pin, language)
        tower = None if net is None else net.model.visual
        sensors = fit.view.sensors("cuda")
        eyes = Camera(*sensors, tower)
        engine = Decoder(language, adapter)
        parts = dict(
            language=fit.view.count(language),
            visual=fit.view.count(tower) if tower is not None else 0,
            adapter=meta["adapter"],
            eyes=fit.view.count(sensors[0].model) + fit.view.count(sensors[1]),
        )
    torch.cuda.synchronize()
    return native, other, engine, eyes, parts, time.perf_counter() - before


def see(cells, eyes):
    raw = torch.from_numpy(np.stack([normalize(luminance(x)) for x in cells])).cuda()
    seen = eyes(raw)
    if not torch.isfinite(seen).all():
        raise ArithmeticError("Nonfinite optical observation")
    return seen


def transfer_vectors(images, rows, eyes):
    keep = sorted({i for r in rows for i in r["objects"]})
    active = see([images[i] for i in keep], eyes)
    vectors = active.new_zeros(len(images), active.size(-1))
    vectors[keep] = active
    return vectors


@torch.inference_mode()
def measure(arm, folder, t, roster, visits):
    fixed = {}
    results = {}
    mark = time.perf_counter()
    native, other, engine, eyes, parameters, restore = turn(arm, t["fits"].get(arm))
    plan = pages(roster, visits, arm)
    index, cells = recover(native, roster, plan)
    prompts = requests(roster, plan, index, arm)
    vectors = see(cells, eyes)
    torch.cuda.synchronize()
    optics = time.perf_counter() - mark - restore
    print("ready", parameters, arm, len(plan), len(index), restore, optics, flush=True)

    answers, results["articles"] = emit(
        engine, native if arm == "native" else other, vectors, prompts, plan, native=arm == "native"
    )
    fixed["articles"] = save_rows(folder / "articles.jsonl.gz", answers)
    transfer_cost = None
    if arm != "native":
        mark = time.perf_counter()
        panel, ix = tests()
        images, rows = compare.raw_input(panel, ix)
        prompts = compare.make_requests(native, other, rows, arm == "handles")
        vectors = transfer_vectors(images, rows, eyes)
        torch.cuda.synchronize()
        transfer_cost = time.perf_counter() - mark
        for key in ("visible", "hidden"):
            answers, results[key] = emit(
                engine, other, vectors, prompts, ix, hide=key == "hidden", length=compare.LIMIT
            )
            fixed[key] = save_rows(folder / (key + ".jsonl.gz"), answers)
    return dict(
        parameters=parameters,
        files=fixed,
        reports=results,
        sources=len(index),
        load_seconds=restore,
        article_assembly=optics,
        transfer_assembly=transfer_cost,
    )


def main(arm, pin):
    started = time.perf_counter()
    info, folder = locations(arm)
    assert not info.exists() and not folder.exists()
    folder.parent.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    b = signatures()
    t, questions, roster, visits = lookup.originals(pin)
    lookup.gpu()
    with TemporaryDirectory(dir=folder.parent) as work:
        report = measure(arm, Path(work), t, roster, visits)
        assert signatures() == b
        report.update(
            arm=arm,
            bindings=b,
            consultations=pin,
            questions=len(questions),
            cost=lookup.end_cost(started),
        )
        Path(work).rename(folder)
    write(info, report)
    print("sealed", arm, sha(info), report["reports"], report["cost"], flush=True)


def validate(pin, weights):
    _, questions, roster, visits = lookup.originals(pin)
    b = signatures()
    _, ix = tests()
    assert set(weights) == set(ARMS)
    for arm, k in weights.items():
        info, folder = locations(arm)
        if not k or sha(info) != k:
            raise ValueError("Unsealed arm")
        data = read(info)
        assert data["arm"] == arm and data["bindings"] == b and data["consultations"] == pin
        assert data["questions"] == len(questions) and data["cost"]["swap"] == 0
        assert set(data["files"]) == (
            {"articles"} if arm == "native" else {"articles", "visible", "hidden"}
        )
        for key, digest in data["files"].items():
            records = list(load_rows(folder / (key + ".jsonl.gz"), digest))
            ids = pages(roster, visits, arm) if key == "articles" else ix
            assert [v["id"] for v in records] == ids
            assert all(v["stop"] in ("eos", "cap", "capacity") for v in records)
            assert len(records) == data["reports"][key]["n"]
    return questions, roster, visits


def close(pin, *arms):
    root = sheets.cpu()
    mark = time.perf_counter()
    if SEAL.exists():
        raise FileExistsError(SEAL)
    weights = dict(zip(ARMS, arms, strict=True))
    questions, roster, visits = validate(pin, weights)
    write(
        SEAL,
        dict(
            arms=weights,
            consultations=pin,
            bindings=signatures(),
            n=len(questions),
            projections=len(roster),
            cost=sheets.receipt(root, mark),
        ),
    )
    print("joint", sha(SEAL), flush=True)


def opened(pin):
    if not pin or sha(SEAL) != pin:
        raise ValueError("Expected joint release")
    r = read(SEAL)
    if r["bindings"] != signatures():
        raise ValueError("Changed procedure")
    return validate(r["consultations"], r["arms"])


if __name__ == "__main__":
    if sys.argv[1] == "close":
        close(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
