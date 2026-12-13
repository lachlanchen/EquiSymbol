"""Local answer run with an inspectable optical sequence before each feedback symbol."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import importlib.metadata as metadata
import cv2
import torch

from radial.stream_exchange import dumps, loads
from radial.stream_folio import Folio
from radial.stream_page_language import PageLanguage
from radial.stream_partner import STOPS
from research import prepare_stream_page_language as data
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy

HERE = "research/emit_stream_page_language.py"
FREEZE = data.OUT / "freeze.json"
ROOT = data.ROOT / "replies"
LAYERS = (
    "actions",
    "exchange",
    "factor_code",
    "folio",
    "page_language",
    "partner",
    "raster",
    "selection_base",
    "tape",
    "visible_decode",
    "visible_law",
    "visual_slots",
)
PIN = "ee5f712c51babba57c26128d3af6a145d2bc915a96d959b1542ab975b70e41f6"
POLICY = "maximum_path"
REPLAY_PER_CLASS = 16


def pins():
    return {
        path: sha(path)
        for path in [
            HERE,
            data.HERE,
            "research/stream_runtime.py",
            "research/train_stream_corpus.py",
            "research/stream_foreign_features.py",
            *[f"radial/stream_{k}.py" for k in LAYERS],
        ]
    }


class Archive:
    def __init__(self, z, joint):
        self.z = z
        self.joint = joint
        self.saved = set()

    def put(self, folio):
        packet = self.joint.encode(folio)
        blob = dumps(packet)
        key = data.digest(blob)
        if key not in self.saved:
            replay = loads(blob, self.joint)
            assert replay.surface_hash == folio.fingerprint
            self.z.writestr(ZipInfo(key), blob)
            self.saved.add(key)
        return key


def summary(mark):
    return [len(mark.surface), mark.surface.fingerprint, mark.boundary]


def group(row):
    return row["task"] if row["image"] is None else "photograph"


def prepare(model, archive, row, images):
    # Transport the reading itself through the portable glyph payload. The
    # photo arm has only the question frame on that rail.
    joint = archive.joint
    spelling = joint.alphabet.spelling
    cells = spelling.render(row["text"].encode())
    wire = archive.put(cells)
    restored = joint.read(joint.encode(cells)).cells
    text = spelling.bytes(restored).decode()
    assert text == row["text"] and cells.fingerprint == restored.fingerprint
    photo = None
    if row["image"]:
        photo = images.read(row["image"])
        assert data.digest(photo) == row["image"]
    question = model.prepare(text, photo)
    return question, wire


def actual(archive, answer, seen):
    assert seen == [summary(s) for s in answer.strokes] and len(seen) == len(answer.feedback)
    assert (answer.stop == "eos") == bool(answer.feedback[-1] in STOPS)
    assert all(q not in STOPS for q in answer.feedback[:-1])
    raw = Folio(tuple(g for m in answer.strokes for g in m.surface.cells))
    text = archive.joint.alphabet.spelling.bytes(answer.reading).decode("utf-8", "replace")
    assert answer.text is None or answer.text == text
    return dict(
        strokes=seen,
        ids=list(answer.feedback),
        physical=archive.put(raw),
        wire=archive.put(answer.reading),
        valid_utf8=answer.text is not None,
        text=text,
        stop=answer.stop,
    )


def answer(model, archive, images, i, row, control):
    begin = perf_counter()
    q, source = prepare(model, archive, row, images)
    before = perf_counter()
    cap = data.old.CAP[row["task"]]
    emitted = []

    def observe(t, m):
        assert t == len(emitted)
        emitted.append(summary(m))

    reply = model.generate(q, limit=cap, show=observe, compare=control)
    torch.cuda.synchronize()
    end = perf_counter()
    assert 0 < len(emitted) <= cap and (reply.stop == "eos" or len(emitted) == cap)
    record = actual(archive, reply, emitted)
    return dict(
        index=i,
        task=row["task"],
        key=row["key"],
        image=row["image"],
        source=source,
        prompt=q.describe(),
        **record,
        measured=control is not None,
        time=dict(input=before - begin, reply=end - before, archive=perf_counter() - end),
    )


def collect(model, requests, joint, dest):
    controls = {}
    stats = {}
    results = []
    start = perf_counter()
    with ZipFile(data.PHOTOS) as src, ZipFile(dest / "pixels.zip", "w") as z:
        archive = Archive(z, joint)
        for i, row in enumerate(requests):
            name = group(row)
            counter = stats.setdefault(name, Counter())
            compare = controls.setdefault(name, {}) if counter["n"] < REPLAY_PER_CLASS else None
            ans = answer(model, archive, src, i, row, compare)
            counter.update(
                n=1,
                positions=len(ans["prompt"]["ids"]),
                steps=len(ans["ids"]),
                visual=sum(v["positions"] for v in ans["prompt"]["images"]),
                **ans["time"],
            )
            results.append(ans)
            if i < 3 or (i + 1) % 100 == 0 or i + 1 == len(requests):
                print(
                    "row",
                    i + 1,
                    len(requests),
                    "steps",
                    sum(a["steps"] for a in stats.values()),
                    "seconds",
                    round(perf_counter() - start, 2),
                    flush=True,
                )
    assert set(stats) == {"read", "translate", "photograph"}
    assert all(a["n"] >= REPLAY_PER_CLASS for a in stats.values())
    assert all(a["steps"] for a in controls.values())
    f = dest / "replies.jsonl.gz"
    stamp = save_rows(f, results)
    assert [v["key"] for v in load_rows(f, stamp)] == [r["key"] for r in requests]
    return dict(classes=stats, comparisons=controls, distinct_wires=len(archive.saved))


def verified(freeze):
    if not freeze or not __debug__ or sha(FREEZE) != freeze:
        raise ValueError("Need the independent combined answer digest")
    r = read(FREEZE)
    assert r["inputs"] == PIN and r["bindings"] == pins() and r["policy"] == POLICY
    meta, roster, requests = data.verify(PIN)
    assert r["physical"] == meta["physical"] and r["logical"] == meta["logical"]
    assert {p.name: sha(p) for p in ROOT.iterdir()} == r["files"]
    assert set(r["files"]) == {"pixels.zip", "replies.jsonl.gz"}
    f = "replies.jsonl.gz"
    rows = list(load_rows(ROOT / f, r["files"][f]))
    assert len(rows) == len(requests)
    expected = set()
    for i, (a, q) in enumerate(zip(rows, requests, strict=True)):
        assert all(q[k] == a[k] for k in ("key", "image", "task")) and i == a["index"]
        assert 0 < len(a["ids"]) == len(a["strokes"]) <= data.old.CAP[q["task"]]
        assert a["stop"] == ("eos" if a["ids"][-1] in STOPS else "cap")
        assert a["stop"] == "eos" or len(a["ids"]) == data.old.CAP[q["task"]]
        expected.update(a[k] for k in ("source", "wire", "physical"))
    with ZipFile(ROOT / "pixels.zip") as z:
        assert len(expected) == len(z.namelist()) == r["observed"]["distinct_wires"] and expected == set(
            z.namelist()
        )
        assert all(data.digest(z.read(key)) == key for key in expected)
    return r, roster, requests, rows


@torch.inference_mode()
def run(pin):
    t = perf_counter()
    if not __debug__ or not pin == PIN or ROOT.exists() or FREEZE.exists():
        raise ValueError("Require authenticated schedule and new destination")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    sig = pins()
    meta, roster, requests = data.verify(pin)
    with job(0.75) as runtime, TemporaryDirectory(dir=data.ROOT) as tmp:
        assert runtime.world == 1 and "4090" in torch.cuda.get_device_name()
        from transformers.models.qwen3_vl import modeling_qwen3_vl as impl

        versions = {
            k: metadata.version(k)
            for k in ["torch", "transformers", "tokenizers", "numpy", "safetensors", "pillow"]
        }
        software = sha(impl.__file__)
        before = energy(runtime.gpus)
        start = perf_counter()
        _, joint = data.old.lexicon()
        model = PageLanguage.load(joint.alphabet.spelling.tiles, device=runtime.device)
        assert model.partner.basis == "direct" and not model.partner.net.training
        assert not any(p.requires_grad for p in model.partner.net.parameters())
        torch.cuda.synchronize()
        load = perf_counter() - start
        params = model.partner.model_parameters
        vision = model.partner.visual_parameters
        print("load", params, vision, round(load, 3), flush=True)
        observed = collect(model, requests, joint, Path(tmp))
        torch.cuda.synchronize()
        after = energy(runtime.gpus)
        files = {p.name: sha(p) for p in Path(tmp).iterdir()}
        assert pins() == sig and sha(data.CARD) == PIN and sha(data.QUESTIONS) == meta["questions"]
        measure = resources(t)
        assert measure["allocated"] <= 21 * 2**30 and measure["swap"] == 0
        assert measure["cgroup_peak"] <= 20 * 2**30 and measure["wall_seconds"] < 21600
        Path(tmp).rename(ROOT)
    write(
        FREEZE,
        dict(
            inputs=pin,
            revision=data.REV,
            bindings=sig,
            policy=POLICY,
            gpu=runtime.gpus,
            parameters=params,
            vision=vision,
            load_seconds=load,
            versions=versions,
            implementation=software,
            observed=observed,
            physical=len(requests),
            logical=len(roster),
            energy_before=before,
            energy_after=after,
            resources=measure,
            files=files,
        ),
    )
    print(sha(FREEZE), measure, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
