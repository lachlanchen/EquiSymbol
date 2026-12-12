"""Generate replies before grading on held-out calligraphy and fixed historical regression inputs."""

from __future__ import annotations
import sys
import time
import numpy as np
import torch
from safetensors.torch import load_file
from research import emit_stream_interleaved as model
from research.stream_practice_panel import load
from research.train_stream_practice import DRAWS, FIT, ARMS, OUTPUT, LOCAL, STROKE
from research.stream_practice_teacher import RESULT
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows
from research.stream_foreign_features import resources
from radial.stream_atlas import features, luminance, normalize

FREEZE = OUTPUT / "freeze.json"
ROOT = LOCAL / "eval"


def output(name):
    if name not in ("practice", "regression", "cosine", "original", "regression_nearest"):
        raise ValueError("unknown output")
    return ROOT / (name + ".jsonl.gz")


def encoder(info, name, device):
    reader = model.load_reader(STROKE, device)
    if name == "original":
        return reader.model
    arm = info["arms"][name]
    if sha(arm["path"]) != arm["sha"] or arm["updates"] != 12288 or arm["n_weights"] != 264864:
        raise ValueError("uncertified optical state")
    reader.model.load_state_dict(load_file(arm["path"]), strict=True)
    return reader.model.eval()


def verify(fit, panel, test):
    if sha(FIT) != fit:
        raise ValueError("training receipt")
    h = read(FIT)
    chosen = h["selected"]
    if (
        sha(DRAWS) != h["learning"]
        or sha(RESULT) != h["teacher"]
        or h["cost"]["swap"]
        or chosen != max(ARMS, key=lambda k: h["arms"][k]["dev"]["right"])
    ):
        raise ValueError("not selected on development")
    n, ink, cases = load(panel)
    if n["inputs"] != read(DRAWS)["inputs"]:
        raise ValueError("mismatched NCCU documents")
    b = model.validate(test)
    return h, n, ink, cases, b


def descriptor(net, letters):
    x = np.stack([normalize(luminance(g)) for g in letters])
    return features(net, torch.from_numpy(x), 4, cap=256)


def run(fit, panel, test):
    if FREEZE.exists() or ROOT.exists():
        raise FileExistsError(FREEZE)
    start = time.perf_counter()
    model.cv2.setNumThreads(1)
    h, n, ink, cases, b = verify(fit, panel, test)
    chosen = h["selected"]
    lang = b["authorized"][str(model.SELECTION)]
    adapter_sha = b["authorized"][str(model.receipt("visual"))]
    letters = model.images(b)
    previous = model.requests(b, letters)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with model.job(0.56) as owner:
        if owner.world != 1:
            raise ValueError("one GPU required")
        device = owner.device
        system = model.restore("chosen", lang, device)
        add = model.load_fit("visual", adapter_sha, lang, STROKE, system.net.cfg, device)
        desc = {}
        cosine = {}
        t = time.perf_counter()
        for name in ("original", *ARMS):
            eye = encoder(h, name, device)
            desc[name] = descriptor(eye, ink)
            cosine[name] = model.nearest_only(cases, desc[name])
            if len(cosine[name]) != len(cases):
                raise ValueError("incomplete cosine")
        z = descriptor(encoder(h, chosen, device), letters)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t
        ROOT.mkdir()
        files = dict(
            cosine=save_rows(
                output("cosine"),
                [dict(id=i, scores={k: v[i] for k, v in cosine.items()}) for i in range(len(cases))],
            ),
            regression_nearest=save_rows(output("regression_nearest"), model.nearest_only(previous, z)),
        )
        timing = {}
        for name, bank, items in [
            ("original", desc["original"], cases),
            ("practice", desc[chosen], cases),
            ("regression", z, previous),
        ]:
            ids, stats = model.emit("visual", system, add, items, bank)
            files[name] = save_rows(output(name), ids)
            timing[name] = stats
        stats = resources(start)
        if stats["swap"] or stats["allocated"] > 14 * 2**30 or stats["wall_seconds"] > 5400:
            raise MemoryError(stats)
        write(
            FREEZE,
            dict(
                fit=fit,
                panel=panel,
                test=test,
                source=sha(__file__),
                bindings=model.sources(),
                language=lang,
                adapter=adapter_sha,
                chosen=chosen,
                files=files,
                optical=seconds,
                timing=timing,
                cost=stats,
            ),
        )
        print("closed", sha(FREEZE), stats, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
