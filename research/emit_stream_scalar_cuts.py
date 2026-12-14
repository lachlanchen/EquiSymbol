"""Transfer the continued reader to the same pictures, questions and translation requests."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import cv2
import torch

from radial.stream_scalar import ScalarLens
from radial.stream_entrance import VisualDecoder
from radial.stream_unlabelled_reader import camera
from radial.stream_selection_base import lexicon, frozen, PIN
from research import emit_stream_entrance as prev
from research import measure_stream_scalar_cuts as dev
from research import train_stream_scalar_cuts as fit
from research import emit_stream_scalar as control
from research.emit_stream_scalar import OLD_TRANSFER, SCORES, RECOUNT, look, requests
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.stream_foreign_features import resources
from research.stream_runtime import job

HERE = "research/emit_stream_scalar_cuts.py"
FROZEN = fit.PUBLIC / "freeze.json"
RELEASE = fit.LOCAL / "release"
RELEASE_CONTROL = "5d11091c2ff2605619aeaccbda390606f93194ad95073ba8fd596a1b2b4e53d6"


def bindings(pin, development):
    if not __debug__ or sha(dev.OUT) != development or sha(prev.FROZEN) != OLD_TRANSFER:
        raise ValueError("Use authenticated comparisons")
    assert (
        sha(prev.PUBLIC / "result.json") == SCORES and sha(prev.PUBLIC / "verification.json") == RECOUNT
    )
    assert sha(control.FROZEN) == RELEASE_CONTROL
    a = read(dev.OUT)
    assert a["control_script"] == sha(dev.PREVIOUS)
    assert a["fit"] == pin and a["script"] == sha(dev.HERE)
    assert all(sha(dev.REPLIES / k) == p for k, p in a["files"].items())
    assert fit.verify(pin)["protocol"] == fit.DESIGN
    return prev.bind() | {
        k: sha(k) for k in (HERE, control.HERE, dev.HERE, fit.CODE, fit.HERE, prev.HERE)
    }


def verify(pin):
    if not __debug__ or sha(FROZEN) != pin:
        raise ValueError("Require the complete reply seal")
    m = read(FROZEN)
    assert m["language"] == PIN and m["source"] == prev.SOURCE and m["old"] == OLD_TRANSFER
    assert m["bindings"] == bindings(m["fit"], m["dev"])
    assert set(m["files"]) == {"pixels.zip", "cases.jsonl.gz", "outputs.jsonl.gz", "readings.jsonl.gz"}
    assert all(sha(RELEASE / k) == h for k, h in m["files"].items())
    articles = prev.inputs.check(prev.SOURCE)
    parts = []
    for name in ("cases", "outputs", "readings"):
        path = name + ".jsonl.gz"
        parts.append(list(load_rows(RELEASE / path, m["files"][path])))
        assert len(parts[-1]) == m["counts"][name]
    assert len(parts[0]) == 2232
    return m, articles, *parts


@torch.inference_mode()
def main(pin, development):
    t = perf_counter()
    cv2.setNumThreads(1)
    if FROZEN.exists() or RELEASE.exists():
        raise ValueError("Preserve the original forecasts")
    before = bindings(pin, development)
    articles = prev.inputs.check(prev.SOURCE)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    with job(0.8) as run, TemporaryDirectory(dir=fit.LOCAL) as d:
        if run.world != 1 or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("One 4090 only")
        dest = Path(d)
        start = perf_counter()
        codec, joint = lexicon()
        pages = prev.inputs.load_ink(joint, articles)
        load = perf_counter() - start
        start = perf_counter()
        reader = ScalarLens(camera(device=run.device), fit.restore(run.device))
        net, info = frozen(run.device)
        decoder = VisualDecoder(net, codec, joint.alphabet)
        torch.cuda.synchronize()
        restore = perf_counter() - start
        start = perf_counter()
        h = dict(look(reader, pages))
        q, pool = requests(codec, articles, h)
        preprocess = perf_counter() - start
        save_rows(
            dest / "readings.jsonl.gz",
            (
                dict(address=k, source=v.original.fingerprint, digits=v.digits, confidence_log=v.logp)
                for k, v in h.items()
            ),
        )
        save_rows(dest / "cases.jsonl.gz", q)
        print("inputs", load, restore, preprocess, len(h), len(q), flush=True)
        replies, times = prev.generate(decoder, joint, pool, dest)
        save_rows(dest / "outputs.jsonl.gz", replies)
        files = {p.name: sha(p) for p in sorted(dest.iterdir())}
        assert articles == prev.inputs.check(prev.SOURCE) and bindings(pin, development) == before
        cost = resources(t)
        assert (
            cost["wall_seconds"] < 10800
            and cost["allocated"] < 21 * 2**30
            and cost["cgroup_peak"] < 20 * 2**30
            and not cost["swap"]
        )
        dest.rename(RELEASE)
        write(
            FROZEN,
            dict(
                fit=pin,
                dev=development,
                bindings=before,
                language=PIN,
                backbone=info,
                source=prev.SOURCE,
                old=OLD_TRANSFER,
                files=files,
                counts=dict(
                    cases=len(q),
                    outputs=len(replies),
                    readings=len(h),
                    cells=sum(map(len, pages.values())),
                ),
                timing=dict(load=load, restore=restore, preprocess=preprocess, **times),
                cost=cost,
            ),
        )
        print(sha(FROZEN), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
