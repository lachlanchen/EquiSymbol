"""One terminal series per writer using sealed streams and the standard interactive weights."""

from __future__ import annotations
from time import perf_counter
import sys
import cv2
import torch

from research import stream_drawing_questions as data
from research import stream_drawing_articles as packets
from research import emit_stream_dialogue as opt
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

ARMS = ("native", "small")
SOURCE = "research/emit_stream_drawing_answers.py"
SEAL = data.OUT / "freeze.json"


def files(arm):
    if arm not in ARMS:
        raise ValueError("Unregistered writer")
    return data.OUT / (arm + ".json"), data.LOCAL / (arm + ".answers.jsonl.gz")


def signature():
    return opt.signatures() | {
        f: sha(f) for f in (SOURCE, packets.MODULE, "radial/stream_drawing_book.py")
    }


def assets(arm, pin):
    path = opt.lookup.OLD if arm == "native" else opt.fit.OUT / "small.json"
    if sha(path) != pin or arm == "native" and pin != opt.lookup.CHOICE:
        raise ValueError("Supply the previously measured writer")
    if arm == "small":
        report = read(path)
        assert sha(opt.fit.LOCAL / "small.safetensors") == report["weights"] and report["mode"] == arm
    return pin


def dictionary(native, jobs):
    """Bind the positions of a page back to the sole original ink at each slot."""
    roster = {}
    refs = {}
    cells = []
    for job in jobs:
        path = job["article"]
        if path not in roster:
            page = opt.lookup.restore(native, packets.FOLDER, path)
            digests = []
            for x in page.cells:
                if x.text is not None:
                    continue
                k = x.digest
                if k not in digests:
                    digests.append(k)
                if k in refs:
                    assert cells[refs[k]] == x.anonymous()
                else:
                    refs[k] = len(cells)
                    cells.append(x.anonymous())
            roster[path] = digests
        if job["bank"] != roster[path]:
            raise ValueError("Missing physical address")
    return refs, cells


@torch.inference_mode()
def generate(arm, source, pin):
    start = perf_counter()
    cv2.setNumThreads(1)
    out, file = files(arm)
    assert not SEAL.exists() and not out.exists() and not file.exists()
    b = signature()
    assets(arm, pin)
    meta, _, jobs = packets.requests(source)
    opt.lookup.gpu()
    native, other, engine, eyes, parts, load = opt.turn(arm, pin)
    plan = list(range(len(jobs)))
    t = perf_counter()
    index, cells = dictionary(native, jobs)
    prompts = opt.requests(jobs, plan, index, arm)
    vectors = opt.see(cells, eyes)
    torch.cuda.synchronize()
    optical = perf_counter() - t
    assert len(cells) == meta["pictures"]
    print("prepared", arm, parts, load, optical, len(prompts), flush=True)
    responses, stats = opt.emit(
        engine,
        native if arm == "native" else other,
        vectors,
        prompts,
        plan,
        native=arm == "native",
        length=256,
    )
    assert (
        stats["n"] == len(jobs)
        and b == signature()
        and assets(arm, pin) == pin
        and sha(packets.INDEX) == source
    )
    ledger = save_rows(file, responses)
    write(
        out,
        dict(
            arm=arm,
            source=source,
            fit=pin,
            bindings=b,
            parameters=parts,
            responses=ledger,
            load=load,
            prepare=optical,
            run=stats,
            cost=opt.lookup.end_cost(start),
        ),
    )
    print(sha(out), stats, flush=True)


def check(source, native, small):
    pins = dict(native=native, small=small)
    meta, logical, jobs = packets.requests(source)
    b = signature()
    answers = {}
    for arm, pin in pins.items():
        out, path = files(arm)
        if not pin or sha(out) != pin:
            raise ValueError("Missing writer evidence")
        receipt_ = read(out)
        assert receipt_["arm"] == arm and receipt_["source"] == source and receipt_["bindings"] == b
        assets(arm, receipt_["fit"])
        ans = list(load_rows(path, receipt_["responses"]))
        assert len(ans) == len(jobs) and all(x["id"] == i for i, x in enumerate(ans))
        answers[arm] = ans
    return meta, logical, jobs, answers


def close(source, native, small):
    start = perf_counter()
    cg = cpu()
    if SEAL.exists():
        raise FileExistsError(SEAL)
    meta, _, jobs, ans = check(source, native, small)
    assert len(ans) == 2 and len(jobs) == meta["physical"]
    write(
        SEAL,
        dict(
            inputs=source,
            native=native,
            small=small,
            physical=2 * len(jobs),
            logical=2 * meta["logical"],
            modules=signature(),
            cost=receipt(cg, start),
        ),
    )
    print(sha(SEAL))


def completed(pin):
    if not pin or sha(SEAL) != pin:
        raise ValueError("Supply the joint digest")
    receipt_ = read(SEAL)
    assert receipt_["modules"] == signature()
    return check(receipt_["inputs"], receipt_["native"], receipt_["small"])


if __name__ == "__main__":
    if sys.argv[1] == "close":
        close(*sys.argv[2:])
    else:
        generate(*sys.argv[1:])
