"""Each question invokes one trained editor on the same resident language and picture weights."""

from __future__ import annotations
import sys
import cv2
import numpy as np
import torch

from tempfile import TemporaryDirectory
from time import perf_counter

from radial.stream_dispatch import Gate, ARMS
from radial.stream_shared_editor import SharedEditor, FIELD, ILLUSTRATED
from radial.stream_excerpt_reader import NATIVE, ASSISTANT
from radial.stream_unified import Model
from radial.stream_local_words import Bound
from research import train_stream_dispatch as fit
from research import emit_stream_order as trial
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.stream_exam_kit import save_rows, load_rows

initial = trial.initial
docs = trial.docs
qs = trial.qs
PRIVATE = qs.PRIVATE.parent / "dispatch"
ROOT = PRIVATE / "native"
RELEASE = fit.OUT / "freeze.json"
BASE = "555a6d17f6aae28895978155916dd53006c6cf2e724170b8283ae5c61c1c4c43"
MODEL = "87bd784316694a58f17513f9b60076c50354ceacc83d9deb2189860d6b08b75f"


def bindings():
    fit.verified(MODEL)
    assert __debug__ and sha(trial.RELEASE) == BASE
    prior = read(trial.RELEASE)
    assert prior["fits"]["early"] == ILLUSTRATED and prior["fits"]["inherited"] == FIELD
    assert (
        prior["bindings"] == trial.contract(prior["fits"]["late"], ILLUSTRATED, fit.RECIPE)["bindings"]
    )
    return prior["bindings"] | {
        str(k): sha(k)
        for k in [
            "radial/stream_shared_editor.py",
            "radial/stream_dispatch.py",
            "research/emit_stream_dispatch.py",
            "research/train_stream_dispatch.py",
            "research/check_stream_dispatch_load.py",
            fit.ARTIFACT,
            fit.FILE,
            fit.OUT / "load.json",
            trial.RELEASE,
        ]
    }


def restored(joint, pack, case):
    return docs.reopen(joint, qs.FOLDER if pack == "fresh" else docs.FOLDER, case["packet"])


def select(gate, joint, pack, queries):
    # No access to subject identities, reference answers or document contents.
    start = perf_counter()
    chosen = []
    for j, q in enumerate(queries):
        visual = restored(joint, pack, q).strip_labels()
        c = gate.score(visual)
        assert q["index"] == j and c.visual == visual.fingerprint
        chosen.append(dict(index=j, **c.report()))
    return chosen, perf_counter() - start


def partition(groups, indices):
    parts = {key: [] for key in ARMS}
    for j, i in enumerate(indices):
        parts[groups[i]["selected"]].append(j)
    return parts


def generate(bank, choices, source_index, bounds, vector, cap):
    assert len(source_index) == len(bounds)
    complete = []
    costs = {}
    for arm, ids in partition(choices, source_index).items():
        if not ids:
            continue
        print("group", arm, len(ids), cap, flush=True)
        results, metric = initial.writer.emit(
            bank.members[arm], bank.joint, vector, [bounds[j] for j in ids], ids, native=True, length=cap
        )
        assert [r["id"] for r in results] == ids and metric["n"] == len(ids)
        costs[arm] = metric
        for r in results:
            r["route"] = arm
        complete.extend(results)
    complete.sort(key=lambda r: r["id"])
    assert [r["id"] for r in complete] == list(range(len(bounds)))
    return complete, costs


def block(engine, pack, folder):
    start = perf_counter()
    q, roster, pages, base = trial.layout(pack == "fresh")
    folder.mkdir()
    choices, timing = select(engine.gate, engine.joint, pack, q)
    save_rows(folder / "choices.jsonl.gz", choices)
    calls, lookups = generate(
        engine, choices, range(len(q)), [Bound(tuple(r["lookup"]), (), ()) for r in q], None, 96
    )
    extra, more, selected = trial.render_lookup(
        engine.agent, calls, roster, q, pages, folder, pack == "fresh"
    )
    mark = perf_counter()
    index, art = initial.collect(engine.joint, pages, extra, folder)
    images = torch.from_numpy(np.stack([initial.normalize(initial.luminance(g)) for g in art]))
    vectors = initial.features(engine.reader.model, images, engine.reader.views, cap=256)
    torch.cuda.synchronize()
    optics = perf_counter() - mark
    prompts = base + more
    visible = pages + extra
    args = [
        Bound(tuple(b["prompt"]), (), tuple(index[i] for i in visible[b["article"]]["bank"]))
        for b in prompts
    ]
    results, costs = generate(engine, choices, [b["index"] for b in prompts], args, vectors, 256)
    save_rows(folder / "answers.jsonl.gz", results)
    return dict(
        queries=len(q),
        replies=len(results),
        physical_images=len(art),
        route_s=timing,
        optics_s=optics,
        lookup=lookups,
        articles=selected,
        writes=costs,
        assets={p.name: sha(p) for p in sorted(folder.iterdir())},
        seconds=perf_counter() - start,
    )


def verify(pin):
    if not pin or sha(RELEASE) != pin:
        raise ValueError("Need both original and reworded native answers")
    v = read(RELEASE)
    assert (
        v["bindings"] == bindings()
        and v["fit"] == MODEL
        and v["freeze"] == BASE
        and not v["cost"]["swap"]
    )
    joint = docs.language()[1]
    gat = Gate.load(MODEL)
    sources = {}
    traces = {}
    for pack in trial.PACKS:
        folder = ROOT / pack
        b = v["panels"][pack]
        assert {f.name: sha(f) for f in folder.iterdir()} == b["assets"]
        queries, _, pages, original = sources[pack] = trial.layout(pack == "fresh")
        choices, opened, more, replies = [
            list(load_rows(folder / (k + ".jsonl.gz"), b["assets"][k + ".jsonl.gz"]))
            for k in ("choices", "visits", "additional", "answers")
        ]
        extra = read(folder / "extra.json")
        assert len(queries) == b["queries"] == (qs.NEW if pack == "fresh" else qs.OLD)
        assert [x["index"] for x in opened] == list(range(len(queries)))
        assert choices == select(gat, joint, pack, queries)[0]
        assert all(
            r["call"]["route"] == choices[i]["selected"] and r["call"]["id"] == i
            for i, r in enumerate(opened)
        )
        assert [m["index"] for m in more] == [a["index"] for a in opened if not a["equivalent"]]
        assert all(len(pages) <= a["article"] < len(pages) + len(extra) for a in more)
        for i, (r, s) in enumerate(zip(replies, original + more, strict=True)):
            assert r["id"] == i and r["route"] == choices[s["index"]]["selected"]
            assert r["stop"] in ("capacity", "cap", "eos")
        assert b["replies"] == len(replies)
        traces[pack] = (opened, more, replies, extra)
    return v, sources, traces


@torch.inference_mode()
def main(gate):
    clock = perf_counter()
    assert gate == MODEL and not ROOT.exists() and not RELEASE.exists()
    PRIVATE.mkdir(exist_ok=True)
    fixed = bindings()
    cv2.setNumThreads(1)
    with job(0.766):
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        mark = perf_counter()
        agent, card = Model.load(ASSISTANT, device="cuda", expected=NATIVE)
        try:
            engine = SharedEditor.attach(agent, card, gate)
            torch.cuda.synchronize()
            parts = engine.sizes()
            assert parts == read(fit.OUT / "load.json")["packages"]
            load = perf_counter() - mark
            print("loaded", parts, flush=True)
            with TemporaryDirectory(dir=PRIVATE) as tmp:
                root = trial.Path(tmp)
                panels = {p: block(engine, p, root / p) for p in trial.PACKS}
                assert bindings() == fixed
                result = dict(
                    bindings=fixed,
                    fit=gate,
                    freeze=BASE,
                    components=parts,
                    panels=panels,
                    load_s=load,
                    cost=initial.bound(clock),
                )
                root.rename(ROOT)
            write(RELEASE, result)
            print("complete", sha(RELEASE), result["cost"], flush=True)
        finally:
            agent.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
