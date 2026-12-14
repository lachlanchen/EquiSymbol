"""Closed free generation through a single per-cell law. All controls use the same frozen native model."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import cv2
import torch

from radial.stream_scalar import ScalarLens
from radial.stream_entrance import Request, VisualDecoder
from radial.stream_unlabelled_reader import camera
from radial.stream_selection_base import lexicon, frozen, PIN
from research import emit_stream_entrance as prev
from research import measure_stream_scalar as dev
from research import train_stream_scalar as fit
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.stream_foreign_features import resources
from research.stream_runtime import job

HERE = "research/emit_stream_scalar.py"
FROZEN = fit.PUBLIC / "freeze.json"
RELEASE = fit.LOCAL / "release"
READ = ("scalar", "scalar-swapped", "scalar-both", "scalar-clean", "scalar-noisy")
MATS = READ[:2]
OLD_TRANSFER = "5ab8a718316e9537912796873c3cc677ca5077912ebca98d66b2b85358767b81"
SCORES = "9fc3d67105b0377ff667e3903c4adcbac78b2687480dca11e140844930171cf9"
RECOUNT = "8654fa2261dd654c95b637c723f25b9f73872a20487ac6afb7e5929d363d0be7"


def bindings(pin, development):
    if not __debug__ or sha(dev.OUT) != development or sha(prev.FROZEN) != OLD_TRANSFER:
        raise ValueError("Use authenticated comparisons")
    assert (
        sha(prev.PUBLIC / "result.json") == SCORES and sha(prev.PUBLIC / "verification.json") == RECOUNT
    )
    a = read(dev.OUT)
    assert a["fit"] == pin and a["script"] == sha(dev.HERE)
    assert all(sha(dev.REPLIES / k) == p for k, p in a["files"].items())
    assert fit.verify(pin)["protocol"] == fit.DESIGN
    return prev.bind() | {k: sha(k) for k in (HERE, dev.HERE, fit.CODE, fit.HERE, prev.HERE)}


def requests(codec, articles, values):
    tasks = []
    pool = defaultdict(list)
    by = {r["id"]: r for r in articles}
    for row in articles:
        task = row["task"]
        for j in range(len(row["prompts"])):
            for arm in READ if task == "read" else MATS:
                address = (by[row["donor"]] if arm == "scalar-swapped" else row)["print"]
                other = None
                q = row["questions"][j] if task == "read" else ""
                if arm == "scalar-both":
                    other = row["ask"][j]
                    q = values[other].text
                if arm in ("scalar-clean", "scalar-noisy"):
                    address = row["camera"][arm.split("-")[-1]]["file"]
                index = len(tasks)
                rec = dict(arm=arm, task=task, id=row["id"], number=j, source=address, question=other)
                if not address:
                    tasks.append(dict(**rec, lost=0, answer=None))
                    continue
                parts = prev.fields(task, row["lang"], values[address].text, q)
                prompt = Request.assemble(parts, codec, "hard", prev.CAP[task])
                tasks.append(dict(**rec, lost=prompt.lost, answer=str(index), ids=prompt.prompt.ids))
                pool[task].append((str(index), prompt))
    assert len(tasks) == 344 * len(READ) + 256 * len(MATS)
    return tasks, pool


def look(reader, bank):
    keys = list(bank)
    for left in range(0, len(keys), 32):
        batch = keys[left : left + 32]
        result = reader.read(bank[k] for k in batch)
        for k, v in zip(batch, result, strict=True):
            assert len(v.original) == len(v.digits) == len(v.logp)
            assert v.original is bank[k]
            yield k, v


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
