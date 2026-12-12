"""Generate unassisted and visually assisted replies before the reference join."""

from __future__ import annotations

import json
import sys
import time
import base64
import resource

import cv2
import torch

from radial.stream_page_question import Page, compact, assisted
from radial.stream_exchange import dumps, loads
from radial.stream_folio import Folio, Glyph
from radial.stream_unified import Model
from radial.stream_vision import image_from
from .emit_stream_entry_pairs import contract, DEPLOY
from .calibrate_stream_columns import (
    ROSTER,
    PUBLIC,
    LOCAL,
    checked,
    load_rows,
    inputs,
    sha,
    write,
    key,
    save_rows,
)
from .stream_ancient_material import roster
from .emit_stream_columns import sealed, digest
from .grade_stream_columns import RESULT
from .stream_runtime import job


Q = PUBLIC / "questions"
AREA = LOCAL / "questions"
PROTOCOL = PUBLIC / "questions.md"
LOCK = Q / "requests.json"
FREEZE = Q / "answers.json"
NAMES = ("columns", "old", "none", "columns_other", "old_other")
TYPES = ("photo", "glyphs", "reading", "combined")
ASSIST = TYPES + tuple(k + "_other" for k in TYPES) + ("question",)
ARMS = tuple("compact/" + k for k in NAMES) + tuple("partner/" + k for k in ASSIST)
CAP = 128
INSTRUCTION = "请用中文简短、直接地回答问题。\n"


def sources():
    return {
        str(p): sha(p)
        for p in (
            PROTOCOL,
            "research/emit_stream_columns.py",
            "research/grade_stream_columns.py",
            "research/emit_stream_ancient_qa.py",
            "research/grade_stream_ancient_qa.py",
            "research/native_transfer.py",
            "radial/stream_page_question.py",
            "radial/stream_exchange.py",
            "radial/stream_tape.py",
            "radial/stream_unified.py",
        )
    }


def requested(optics, result, package, partner):
    m = roster(ROSTER)
    doc = checked(RESULT, result)
    if doc["freeze"] != optics or doc["roster"] != ROSTER:
        raise ValueError("Need terminal matched optics")
    spec = contract("with_partner", package, partner)
    proof, rows = sealed(optics)
    cases = m["cases"]["test"]
    assert len(rows) == proof["pages"] == len(cases)
    return dict(
        model=spec,
        code=sources(),
        roster=ROSTER,
        optics=optics,
        result=result,
        package=package,
        partner=partner,
        limit=CAP,
        instruction=key(INSTRUCTION),
        arms=list(ARMS),
        pages=len(rows),
        cases=[
            dict(
                image=x["image"],
                group=x["group"],
                question=x["question"],
                cells=v["images"],
                reading=v["columns"]["sha"],
                old=v["old"]["sha"],
            )
            for x, v in zip(cases, rows, strict=True)
        ],
    )


def reserve(*pins):
    if LOCK.exists():
        raise FileExistsError(LOCK)
    manifest = requested(*pins)
    write(LOCK, manifest)
    print("requests", sha(LOCK), manifest["pages"])


def authenticate(pin):
    spec = checked(LOCK, pin)
    if requested(*(spec[k] for k in ("optics", "result", "package", "partner"))) != spec:
        raise ValueError("Sources changed")
    return spec


def questions():
    # Only the question column leaves this private input projection.
    m = roster(ROSTER)
    items = checked(LOCAL / "test.json", m["private"]["test"])
    out = [z[0] for z in items]
    if [key(q) for q in out] != [r["question"] for r in m["cases"]["test"]]:
        raise ValueError("Question addresses changed")
    return out


def recover(agent, packet, raw):
    page = image_from(raw)
    if packet["deferred"]:
        try:
            seen = agent.camera(raw)
        except ValueError:
            if packet["columns"]["error"] is None:
                raise
            folio = Folio(())
        else:
            folio = seen.folio
    else:
        folio = Folio(tuple(Glyph.from_image(page.crop(r["box"])) for r in packet["attributes"]))
    if folio.fingerprint != packet["images"]:
        raise ValueError("Test stream differs")
    data = dumps(agent.joint.encode(folio.strip_labels()))
    if digest(data) != packet["transport"]["compact"]["sha"]:
        raise ValueError("Unexpected compact input stream")
    ink = agent.joint.read(loads(data, agent.joint)).cells
    return Page(page, ink, packet["columns"]["text"])


def packet_records(agent, requests):
    _, rows = sealed(requests["optics"])
    qs = questions()
    data = inputs(ROSTER, "test")
    for i in range(0, len(rows), 2):
        pair = []
        for j in (i, i + 1):
            x, raw = next(data)
            r = rows[j]
            assert x["ordinal"] == j and x["image"] == r["image"] and x["group"] == rows[i]["group"]
            pair.append(
                dict(
                    ordinal=j,
                    image=x["image"],
                    page=recover(agent, r, raw),
                    old=r["old"]["text"],
                    ask=INSTRUCTION + qs[j],
                )
            )
        yield pair


def one(agent, pair, i, arm):
    who, label = arm.split("/")
    recipient = pair[i]
    swap = label.endswith("_other")
    src = pair[i ^ int(swap)]
    mode = label.removesuffix("_other")
    q = recipient["ask"]
    tic = time.perf_counter()
    with torch.inference_mode():
        if who == "compact":
            s = {"columns": src["page"].reading, "old": src["old"], "none": None}[mode]
            answer, request = compact(agent, q, s, limit=CAP)
        else:
            answer, request = assisted(agent, q, src["page"], mode, limit=CAP)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - tic
    tape = agent.joint.encode(answer.visible)
    material = dumps(tape)
    assert agent.joint.read(loads(material, agent.joint)).cells.fingerprint == answer.visible.fingerprint
    return dict(
        ordinal=recipient["ordinal"],
        image=recipient["image"],
        arm=arm,
        source=None if mode in ("none", "question") else src["image"],
        ask=key(q),
        request=request,
        seconds=elapsed,
        output=answer.receipt(),
        display=base64.b64encode(material).decode(),
    )


def paths(i):
    return AREA / ("%03d.jsonl.gz" % i), AREA / ("%03d.json" % i)


def verify(i, pin, request):
    output, check = paths(i)
    info = json.loads(check.read_bytes())
    if info["requests"] != pin or info["offset"] != i:
        raise ValueError("Do not resume incompatible output")
    rows = list(load_rows(output, info["rows"]))
    if [(r["ordinal"], r["arm"]) for r in rows] != [(j, k) for j in (i, i + 1) for k in ARMS]:
        raise ValueError("Unexpected ordering or skipped answer")
    for r in rows:
        n = r["ordinal"]
        src = request["cases"][n]
        j = n ^ int(r["arm"].endswith("_other"))
        expected = (
            None if r["arm"] in ("compact/none", "partner/question") else request["cases"][j]["image"]
        )
        if r["image"] != src["image"] or r["source"] != expected:
            raise ValueError("Unexpected test page")
        if not 1 <= len(r["output"]["actions"]) <= CAP or not r["display"]:
            raise ValueError("Unrecorded emission")
    return rows


def finish(pin):
    out = checked(FREEZE, pin)
    doc = authenticate(out["requests"])
    manifest = out["checks"]
    if len(manifest) * 2 != doc["pages"]:
        raise ValueError("Need every book")
    seen = []
    for j, proof in enumerate(manifest):
        _, check = paths(2 * j)
        assert sha(check) == proof
        seen.extend(verify(2 * j, out["requests"], doc))
    return out, doc, seen


def emit(pin):
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    req = authenticate(pin)
    cv2.setNumThreads(1)
    start = time.perf_counter()
    with job(fraction=0.78) as gpu, torch.inference_mode():
        assert gpu.world == 1
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        agent, _ = Model.load(
            DEPLOY,
            expected=req["model"]["card"],
            device=gpu.device,
            with_shelf=False,
            partner=dict(device="cuda", field=req["model"]["basis"] == "field"),
        )
        checks = []
        try:
            for batch, pair in enumerate(packet_records(agent, req)):
                i = 2 * batch
                path, check = paths(i)
                if not check.exists():
                    out = [one(agent, pair, t, arm) for t in (0, 1) for arm in ARMS]
                    write(
                        check,
                        dict(
                            offset=i,
                            requests=pin,
                            rows=save_rows(path, out),
                            run=sum(r["seconds"] for r in out),
                        ),
                    )
                verify(i, pin, req)
                checks.append(sha(check))
                print(batch + 1, round(time.perf_counter() - start, 2), checks[-1], flush=True)
        finally:
            agent.close()
        assert torch.cuda.max_memory_allocated() <= 19 * 2**30 and req == authenticate(pin)
        write(
            FREEZE,
            dict(
                requests=pin,
                checks=checks,
                seconds_this_process=time.perf_counter() - start,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                device=gpu.usage(),
            ),
        )
        _, _, rows = finish(sha(FREEZE))
        print("answers", len(rows), sha(FREEZE))


if __name__ == "__main__":
    {"reserve": reserve, "emit": emit}[sys.argv[1]](*sys.argv[2:])
