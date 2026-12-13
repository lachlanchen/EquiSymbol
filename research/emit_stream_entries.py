"""Emit every candidate image and visual match matrix without opening the answer key."""

from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys
import time
import tempfile
import zipfile
import fitz
import numpy as np
import torch
from radial.stream_dictionary import Reader, restore, DECISION, winner, cut
from radial.stream_entry_pixels import Region
from radial.stream_folio import png
from radial.stream_sign_readings import native
from research.stream_entry_inventory import PUBLIC, BOOKS, original, fingerprint, source
from research.reserve_stream_entries import RESERVE, SUBSET
from research.stream_legend import sha, read, write
from research.train_stream_entries import ARMS, SCHEDULE, receipt, code, costs, check_host
from research.stream_runtime import job
from research.questions_stream_entry import REQUEST, INBOX


def record(part):
    return PUBLIC / (part + "-freeze.json")


def results(part):
    return SUBSET / ("responses-" + part)


def load_request(part, pin, fits):
    if not __debug__ or sha(REQUEST) != pin or set(fits) != set(ARMS):
        raise ValueError("Unverified request or model")
    data = read(REQUEST)
    assert sha(RESERVE) == data["selection"]
    src = PUBLIC / "inventory.json"
    assert sha(src) == read(RESERVE)["inventory"]
    origin = read(src)["inputs"]
    assert all(sha(source(b)) == origin[b] for b in BOOKS)
    for f, s in data["code"].items():
        assert sha(f) == s
    rule = read(SCHEDULE)
    assert rule["sources"] == code() and rule["teaching"] == data["teaching"]
    for a, r in fits.items():
        assert sha(receipt(a)) == r and read(receipt(a))["schedule"] == sha(SCHEDULE)
    base = INBOX / part
    for f in ("scans.json", "requests.npy"):
        assert sha(base / f) == data[part]["files"][f]
    return read(base / "scans.json"), np.load(base / "requests.npy", allow_pickle=False), data


def row_picture(folder, joint, im, options, stamp):
    answer = []
    for j, p in enumerate(options):
        bounds = cut(im, p.answer)
        panel = Region.select(im, bounds)
        recovered = panel.image()
        assert recovered.tobytes() == im.crop(bounds).tobytes()
        hashes = {}
        for name, wire in (
            ("answer.png", png(recovered)),
            ("answer.eqg", panel.exchange(joint)),
            ("heading.png", png(im.crop(cut(im, p.word)))),
        ):
            folder.writestr(f"{stamp}-{j}-{name}", wire)
            hashes[name] = sha256(wire).hexdigest()
        answer.append(
            dict(
                proposal=asdict(p),
                box=bounds,
                letter_boxes=panel.boxes,
                stream=panel.cells.fingerprint,
                sha256=hashes,
            )
        )
    return answer


def run(part, pin, fits, selected=None):
    start = time.perf_counter()
    cg = check_host()
    if part not in ("dev", "test") or results(part).exists() or record(part).exists():
        raise ValueError("Check split")
    if part == "test":
        assert sha(DECISION) == selected
        decision = read(DECISION)
        assert (
            decision["challenge"] == pin
            and decision["fits"] == fits
            and decision["freeze"] == sha(record("dev"))
        )
        assert decision["predictor"] == sha(Path(__file__))
    else:
        assert selected is None
    pages, fields, inputs = load_request(part, pin, fits)
    outputs = []
    pointer = 0
    seconds = 0
    assembly = 0
    scan = 0
    order = 0
    joint = native()
    assert joint.vocab == inputs["alphabet"]
    with job(0.56) as runner:
        models = [restore(a, fits[a], runner.device) for a in ("free", "balanced")]
        reader = Reader(restore("locator", fits["locator"], runner.device), models[0], 0, runner.device)
        with tempfile.TemporaryDirectory(dir=SUBSET) as work:
            folder = Path(work)
            with ExitStack() as stack:
                docs = {b: stack.enter_context(fitz.open(source(b))) for b in BOOKS}
                archive = stack.enter_context(
                    zipfile.ZipFile(folder / "strips.zip", "x", compression=zipfile.ZIP_STORED)
                )
                for i, page in enumerate(pages):
                    t0 = time.perf_counter()
                    im = original(docs[page["book"]][page["page"] - 1])
                    assert fingerprint(im) == page["pixels"]
                    query = fields[pointer : pointer + len(page["ids"])]
                    pointer += len(query)
                    scan += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    index = reader.index(im)
                    matrices = reader.scores(index, query, models)
                    torch.cuda.synchronize()
                    seconds += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    candidates = row_picture(archive, joint, index.source, index.candidates, i)
                    order += len(candidates)
                    best = {k: [winner(r, index.candidates) for r in v] for k, v in matrices.items()}
                    acceptance = {}
                    if part == "test":
                        for k, v in best.items():
                            t = decision["cutoffs"][k]
                            acceptance[k] = [
                                j if j is not None and matrices[k][h][j] >= t else None
                                for h, j in enumerate(v)
                            ]
                    outputs.append(
                        dict(
                            ids=page["ids"],
                            pixels=page["pixels"],
                            size=im.size,
                            candidates=candidates,
                            scores=matrices,
                            best=best,
                            selections=acceptance,
                        )
                    )
                    assembly += time.perf_counter() - t0
                    if (i + 1) % 20 == 0:
                        print("pages", i + 1, pointer, order, round(seconds, 2), flush=True)
            assert pointer == inputs[part]["requests"] == len(fields)
            write(folder / "scores.json", outputs)
            stamps = {f.name: sha(f) for f in sorted(folder.iterdir())}
            folder.rename(results(part))
        cost = costs(start, cg)
    row = dict(
        part=part,
        challenge=pin,
        fits=fits,
        predictor=sha(Path(__file__)),
        decision=selected,
        pages=len(pages),
        requests=pointer,
        proposals=order,
        files=stamps,
        pdf_seconds=scan,
        matching_seconds=seconds,
        export_seconds=assembly,
        cost=cost,
    )
    write(record(part), row)
    print(part, sha(record(part)), seconds, assembly, cost, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        run("dev", sys.argv[2], dict(zip(ARMS, sys.argv[3:], strict=True)))
    elif sys.argv[1] == "test":
        assert sha(DECISION) == sys.argv[2]
        v = read(DECISION)
        run("test", v["challenge"], v["fits"], sys.argv[2])
    else:
        raise ValueError("Unknown part")
