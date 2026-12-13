"""Five paired interventions on one frozen photo-plus-glyph reader with exhaustive spot replay."""

from __future__ import annotations
import sys
from time import perf_counter
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import cv2
import torch
from research import prepare_stream_image_controls as data
from research import replay_stream_page_language as repeat
from research.stream_runtime import job
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows

run = data.run
ROOT = data.FOLDER / "replies"
RELEASE = data.OUT / "freeze.json"
HERE = "research/emit_stream_image_controls.py"


def pins():
    return run.pins() | {f: sha(f) for f in (HERE, data.FILE, repeat.HERE, str(data.PREP))}


def verify(pin):
    if not pin or not __debug__ or sha(RELEASE) != pin:
        raise ValueError("Require complete controls")
    release = read(RELEASE)
    assert release["bindings"] == pins() and release["original"] == data.PRIOR
    _, roster, questions = data.verify(release["inputs"])
    assert len(roster) == 1720 and len(questions) == release["physical"]
    assert release["files"] == {p.name: sha(p) for p in ROOT.iterdir()}
    v = "replies.jsonl.gz"
    rows = list(load_rows(ROOT / v, release["files"][v]))
    wires = set()
    cap = data.old.old.CAP["read"]
    for i, (q, a) in enumerate(zip(questions, rows, strict=True)):
        assert i == a["index"] and all(a[k] == q[k] for k in ("key", "task", "image"))
        assert 0 < len(a["ids"]) == len(a["strokes"]) <= cap and a["task"] == "read"
        assert a["stop"] == ("eos" if a["ids"][-1] in run.STOPS else "cap")
        assert a["stop"] == "eos" or len(a["ids"]) == cap
        wires.update(a[k] for k in ("source", "wire", "physical"))
    with ZipFile(ROOT / "pixels.zip") as z:
        assert len(wires) == len(z.namelist()) == release["distinct"] and wires == set(z.namelist())
        assert all(data.old.digest(z.read(k)) == k for k in wires)
    return release, roster, questions, rows


def generate(model, joint, folder, cases, questions):
    first = {}
    for c in cases:
        first.setdefault((c["lang"], c["arm"]), c["key"])
    assert len(first) == 10
    marked = set(first.values())
    bykey = {}
    replies = []
    t = perf_counter()
    uses = Counter()
    control = {}
    with ZipFile(data.ROOT / "images.zip") as photos, ZipFile(folder / "pixels.zip", "w") as z:
        archive = run.Archive(z, joint)
        for i, q in enumerate(questions):
            key = q["key"]
            a = run.answer(model, archive, photos, i, q, control if key in marked else None)
            replies.append(a)
            bykey[key] = a
            uses.update(
                n=1,
                actions=len(a["ids"]),
                prefix=len(a["prompt"]["ids"]),
                visual=sum(p["positions"] for p in a["prompt"]["images"]),
                **a["time"],
            )
            if i < 2 or (i + 1) % 100 == 0:
                print(
                    "reply",
                    i + 1,
                    len(questions),
                    uses["actions"],
                    round(perf_counter() - t, 2),
                    flush=True,
                )
        # Seal all native responses without using the repeated calls for selection.
        stamp = save_rows(folder / "replies.jsonl.gz", replies)
        assert len(list(load_rows(folder / "replies.jsonl.gz", stamp))) == len(questions)
        check = []
        t = perf_counter()
        for (lang, arm), key in first.items():
            a = bykey[key]
            q, wire = run.prepare(model, archive, questions[a["index"]], photos)
            assert wire == a["source"] and q.describe() == a["prompt"]
            got = repeat.replay(model, q, a, [])
            assert all(got.values())
            check.append(dict(lang=lang, arm=arm, index=a["index"], **got))
    return dict(
        usage=dict(uses),
        repeated=check,
        replay_seconds=perf_counter() - t,
        distinct=len(archive.saved),
        menu=control,
    )


@torch.inference_mode()
def main(pin):
    t = perf_counter()
    if not __debug__ or ROOT.exists() or RELEASE.exists():
        raise ValueError("Require empty output")
    fixed = pins()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    _, cases, questions = data.verify(pin)
    prior = read(run.FREEZE)
    with job(0.75) as rt, TemporaryDirectory(dir=data.FOLDER) as temp:
        assert rt.world == 1 and "4090" in torch.cuda.get_device_name()
        from transformers.models.qwen3_vl import modeling_qwen3_vl as impl

        assert sha(impl.__file__) == prior["implementation"]
        assert {k: run.metadata.version(k) for k in prior["versions"]} == prior["versions"]
        before = run.energy(rt.gpus)
        clock = perf_counter()
        _, native = data.old.old.lexicon()
        model = run.PageLanguage.load(native.alphabet.spelling.tiles, device=rt.device)
        assert model.partner.basis == "direct" and model.partner.model_parameters == prior["parameters"]
        assert model.partner.visual_parameters == prior["vision"] and not any(
            p.requires_grad for p in model.partner.net.parameters()
        )
        torch.cuda.synchronize()
        load = perf_counter() - clock
        dest = Path(temp)
        counts = generate(model, native, dest, cases, questions)
        torch.cuda.synchronize()
        after = run.energy(rt.gpus)
        files = {p.name: sha(p) for p in dest.iterdir()}
        assert pins() == fixed and sha(data.PREP) == pin
        cost = run.resources(t)
        assert cost["allocated"] <= 21 * 2**30 and not cost["swap"]
        assert cost["cgroup_peak"] <= 20 * 2**30 and cost["wall_seconds"] <= 10800
        dest.rename(ROOT)
    write(
        RELEASE,
        dict(
            original=data.PRIOR,
            inputs=pin,
            bindings=fixed,
            physical=len(questions),
            logical=len(cases),
            **counts,
            load_seconds=load,
            energy_before=before,
            energy_after=after,
            cost=cost,
            files=files,
        ),
    )
    print("done", sha(RELEASE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
