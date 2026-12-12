"""Free illustration on two real inputs, with a position-shifted gallery.
No reference or prediction from the single-sign test is used in a call.
"""

import argparse
import base64
from dataclasses import replace
import os
from pathlib import Path
import resource
import time

import cv2
import torch

from radial.stream_exchange import dumps
from radial.stream_unified import Model
from radial.stream_consult import visual, look
from research.stream_history_pairs import P, D, VIEWS, sha, read, write, h, inputs, decode
from research.stream_runtime import job
from research.stream_exam_kit import save_rows
from research.emit_stream_entry_pairs import intact, contract, DEPLOY

LIMIT = 192
ROUTES = ("native", "stock", "assisted", "moved")
DEST = P / "freeze.json"


def locked(roster, package, partner):
    parent = contract("with_partner", package, partner)
    names = [
        "research/stream_history_pairs.py",
        "research/emit_stream_history.py",
        "research/grade_stream_history.py",
        "research/grade_stream_entry_pairs.py",
        "radial/stream_exchange.py",
        "radial/stream_unified.py",
        "radial/stream_tape.py",
    ]
    return dict(inputs=roster, model=parent, additional={k: sha(k) for k in names}, limit=LIMIT)


def roll(doc):
    if doc is None or len(doc.pictures) <= 1:
        return doc
    return replace(doc, pictures=doc.pictures[1:] + doc.pictures[:1])


def show(agent, entry, view):
    if view not in VIEWS:
        raise ValueError("Unknown input")
    item = entry["typed"] if view == "typed" else decode(entry)
    return agent.see(item, entry["question"])


def save(agent, result):
    # Store the emitted action sequence and a portable rendering including raw raster bytes.
    seq, lookup = intact(result)
    payload = base64.b64encode(dumps(agent.joint.encode(result.visual))).decode()
    return dict(raw=seq, visit=lookup, visual=payload)


def extra(partner, doc, q, shelf):
    call = look(partner, doc, q, shelf)
    return dict(name=call.head, found=call.page is not None, call=call.call.describe())


def inspect(agent, entry, view):
    costs = {}
    then = time.perf_counter()
    q = show(agent, entry, view)
    costs["document"] = time.perf_counter() - then
    replies = {}

    def run(route, fn):
        tic = time.perf_counter()
        result = fn()
        costs[route] = time.perf_counter() - tic
        replies[route] = save(agent, result)
        return result

    # Greedy answer actions, no UTF-8 restriction or forcing of application tags.
    run("native", lambda: agent.native(q, limit=LIMIT, wire=False))
    run("stock", lambda: agent.assisted(q, stock=True, limit=LIMIT))
    joint = run("assisted", lambda: agent.assisted(q, limit=LIMIT))
    if joint.visit is None:
        raise RuntimeError("Missing consultation")
    other = roll(joint.visit.page)
    if other is joint.visit.page:
        replies["moved"] = {"reuse": "assisted"}
        costs["moved"] = 0.0
    else:
        visit = replace(joint.visit, page=other)
        alt = run("moved", lambda: agent.assisted(q, limit=LIMIT, visit=visit))
        if alt.visit.call is not joint.visit.call:
            raise RuntimeError("Lookup changed")
    raw = None
    if view == "drawing":
        tic = time.perf_counter()
        plain = visual(agent.model, q, camera=False, show_slots=False)
        raw = extra(agent.partner, plain, q, agent.model.shelf)
        costs["no_slots_or_text"] = time.perf_counter() - tic
    return dict(
        id=entry["id"],
        view=view,
        question=h(entry["question"]),
        folio=q.seen.folio.fingerprint,
        reading=q.seen.view.text,
        input_kind=q.seen.kind,
        counts=len(q.seen.folio),
        trace=q.carriers,
        replies=replies,
        photo_only=raw,
        seconds=costs,
    )


def targets(i):
    z = D / "original-output" / f"{i:04d}.jsonl.gz"
    return z, Path(str(z) + ".json")


def main(roster, package, partner):
    if DEST.exists():
        raise FileExistsError("Keep the original answers")
    source = inputs(roster)
    spec = locked(roster, package, partner)
    if not source:
        raise ValueError("No cases")
    cv2.setNumThreads(1)
    with job(fraction=0.74) as gpu, torch.inference_mode():
        if gpu.world != 1:
            raise ValueError("Only one device")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        tic = time.monotonic()
        agent, _ = Model.load(
            DEPLOY,
            expected=spec["model"]["card"],
            device=gpu.device,
            partner=dict(device="cuda", field=spec["model"]["basis"] == "field"),
        )
        ready = time.monotonic()
        if agent.model.shelf is None:
            raise ValueError("Missing training collection")
        log = []
        for i, entry in enumerate(source):
            output, stamp = targets(i)
            if not stamp.exists():
                start = time.monotonic()
                digest = save_rows(output, (inspect(agent, entry, k) for k in VIEWS))
                write(
                    stamp,
                    dict(
                        spec=spec,
                        id=entry["id"],
                        file=digest,
                        invocation=os.environ.get("INVOCATION_ID"),
                        seconds=time.monotonic() - start,
                    ),
                )
            item = read(stamp)
            if (
                item["spec"] != spec
                or not item["invocation"]
                or item["id"] != entry["id"]
                or item["file"] != sha(output)
            ):
                raise ValueError("Partial or mismatched case")
            log.append(sha(stamp))
            print(
                "closed", i + 1, round(item["seconds"], 2), round(time.monotonic() - tic, 2), flush=True
            )
        torch.cuda.synchronize()
        elapsed = time.monotonic()
        if spec != locked(roster, package, partner) or inputs(roster) != source:
            raise ValueError("Changed model or sources")
        write(
            DEST,
            dict(
                spec=spec,
                records=log,
                device=gpu.usage(),
                invocation=os.environ.get("INVOCATION_ID"),
                partner_parameters=agent.partner.model_parameters,
                vision_parameters=agent.partner.visual_parameters,
                load_seconds=ready - tic,
                total_seconds=elapsed - tic,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        )
        print("frozen", sha(DEST), len(log))
        agent.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roster")
    p.add_argument("package")
    p.add_argument("partner")
    args = p.parse_args()
    main(args.roster, args.package, args.partner)
