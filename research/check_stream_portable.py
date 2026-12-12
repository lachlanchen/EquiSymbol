"""Close each assistant on a single CPU, preserving unfiltered output bytes."""

from __future__ import annotations

import gc
from dataclasses import asdict
from pathlib import Path
from statistics import median
import os
import sys
import time
import resource

import torch
from safetensors.torch import save_file, load_file
from radial.stream_codec import LIMIT
from radial.stream_open_model import OpenModel
from radial.stream_output import output
from radial.stream_small import package
from radial.stream_precision import Dot, PackedLM
from radial.stream_slim import CausalMoments, narrow
from research.check_stream_slim import sample
from research.check_stream_precision import scored, cached
from research.emit_stream_inline import cpu, receipt
from research.bundle_stream_agent import card_for
from research.stream_legend import ROOT, sha, read, write, EVIDENCE
from research.package_stream_chat import checked, DEPLOY, SMALL
from research.stream_portable_cases import get, DEST, FILE, rank
from research.stream_exam_kit import save_rows


ROSTER = "44de83211a7901beba7adcd2f1bd1b19713af732eb5cb0e17a7b4cd2bc9fe9de"
TEMP = ROOT / "portable"
LEAN = DEST / "narrow.json"
CPU = DEST / "narrow-int8.json"
BUILD = DEST / "build.json"
VARIANTS = dict(full=DEPLOY, int8=SMALL, slim=LEAN, slim8=CPU)
PREDS = TEMP / "decisions.safetensors"


def bindings():
    sources = [
        Path(__file__),
        FILE,
        DEST / "plan.md",
        "research/choose_stream_portable.py",
        "research/stream_portable_cases.py",
        "research/check_stream_slim.py",
        "research/check_stream_precision.py",
        "research/grade_stream_replies.py",
        "research/stream_exam_kit.py",
        "research/package_stream_chat.py",
        *(
            "radial/stream_" + n + ".py"
            for n in (
                "causal",
                "precision",
                "decoding",
                "small",
                "engine",
                "open_model",
                "output",
                "factor_code",
                "actions",
                "language",
                "slim",
            )
        ),
        *sorted(Path("radial/cpu").glob("stream_*.*")),
    ]
    return {str(s): sha(s) for s in sources if Path(s).suffix in (".py", ".json", ".cpp", ".inc", ".md")}


def restore(file):
    packed = file in (SMALL, CPU)
    return OpenModel.load(
        file, expected=sha(file), with_shelf=False, basis="int8" if packed else "direct"
    )


def calibrate(body, groups):
    moments = CausalMoments(body)
    with moments:
        for x in groups.values():
            body.states(x[:, :-1])
    assert len(set(moments.observed)) == 1
    assert moments.observed[0] == sum(x.shape[0] * (x.shape[1] - 1) for x in groups.values())
    clean, ledger = narrow(body, moments.gram, 1664, "ridge")
    return clean, ledger, moments.observed[0]


def publish(clone, head, original):
    params = dict(clone.state_dict())
    if head is not None:
        params.update({"address." + k: v for k, v in head.state_dict().items()})
    slim = TEMP / "narrow.safetensors"
    save_file({k: v.detach().contiguous() for k, v in params.items()}, str(slim))
    base = card_for(
        dict(file=str(slim), config=asdict(clone.cfg)),
        sha(slim),
        original["weights_step"],
        "dialogue",
        original["library"],
        level="research",
    )
    assert base["components"]["address"] == original["components"]["address"]
    assert original["components"]["language"] - base["components"]["language"] == 1966080
    write(LEAN, dict(base, arm=original["arm"], parent=sha(DEPLOY)))
    packed = TEMP / "narrow-int8.safetensors"
    PackedLM(clone.cfg, "int8", Dot(), clone).save(packed)
    previous = read(SMALL)
    aux = None
    if head is not None:
        aux = Path(previous["pointer"]["file"])
        cp = load_file(aux)
        assert sha(aux) == previous["pointer"]["sha256"] and cp.keys() == head.state_dict().keys()
        assert all(torch.equal(value, cp[name]) for name, value in head.state_dict().items())
    write(CPU, package(packed, read(LEAN), address=aux, reference=sha(LEAN)))


@torch.no_grad()
def prepare(pin):
    start = time.perf_counter()
    cg = cpu()
    original = checked(pin)
    proof = bindings()
    if BUILD.exists() or TEMP.exists() or LEAN.exists() or CPU.exists():
        raise FileExistsError("retain width and encoding")
    if (
        sha(FILE) != ROSTER
        or read(EVIDENCE / "precision/decision.json")["selected"] != "int8"
        or read(EVIDENCE / "width/decision.json")["selected"] != "ridge-1664"
    ):
        raise ValueError("unregistered alternative")
    data, windows = sample()
    TEMP.mkdir(parents=True)
    agent, card = restore(DEPLOY)
    clone, logs, num = calibrate(agent.model.language, data["fit"])
    publish(clone, agent.model.address, card)
    agent.close()
    del agent, clone
    gc.collect()
    for p in (LEAN, CPU):
        x, c = restore(p)
        assert c["components"]["address"] == card["components"]["address"]
        x.close()
        del x
        gc.collect()
    assert checked(pin) == original and proof == bindings()
    report = dict(
        parent=pin,
        roster=ROSTER,
        code=proof,
        models={a: sha(k) for a, k in VARIANTS.items()},
        windows=windows,
        per_layer=num,
        calibration=logs,
        resources=receipt(cg, start),
    )
    write(BUILD, report)
    print(sha(BUILD), report["models"], report["resources"])


def load(pin):
    if sha(BUILD) != pin:
        raise ValueError("different calibration")
    result = read(BUILD)
    checked(result["parent"])
    if (
        result["code"] != bindings()
        or result["roster"] != ROSTER
        or result["models"] != {k: sha(x) for k, x in VARIANTS.items()}
    ):
        raise ValueError("altered files or inputs")
    return result


def speed(decoder, groups, choices):
    name = next(iter(groups))
    cached(decoder, groups[name], choices[name])
    events = []
    for _ in range(3):
        events.append({k: cached(decoder, x, choices[k]) for k, x in groups.items()})
    first = [sum(x["first"] for x in row.values()) for row in events]
    rest = [sum(x["remaining"] for x in row.values()) for row in events]
    assert all(r[k]["results"] == events[0][k]["results"] for r in events for k in groups)
    return dict(
        rows=events,
        first=first,
        remaining=rest,
        cache_disagreements=sum(len(r["disagreements"]) for r in events[0].values()),
        prefill_per_s=128 * len(groups) / median(first),
        cached_per_s=32 * len(groups) / median(rest),
    )


def respond(agent, item):
    d = agent.model._session
    start = time.perf_counter()
    inputs = item["ids"]
    if rank(inputs) != item["prompt"]:
        raise ValueError("unregistered prefix")
    observed = d.generate(
        inputs, [t < LIMIT for t in inputs], requests=False, wire=False, limit=item["limit"]
    )
    glyphs = output(agent.channel, observed.ids, observed.stop)
    if glyphs.valid_utf8 != observed.valid_utf8 or (
        glyphs.text is not None and glyphs.text != observed.text
    ):
        raise ValueError("disconnected visual output")
    return dict(
        id=item["id"],
        group=item["group"],
        task=item["task"],
        prompt=item["prompt"],
        ids=observed.ids,
        stop=observed.stop,
        valid=glyphs.valid_utf8,
        text=observed.text,
        hex=glyphs.raw.hex(),
        lost=item["lost"],
        glyphs=glyphs.tiles.fingerprint,
        visible=glyphs.visible.fingerprint,
        wire=glyphs.sent.summary(),
        elapsed=time.perf_counter() - start,
    )


def log(arm):
    return DEST / f"read-{arm}.json"


def ledger(arm):
    return TEMP / f"replies-{arm}.jsonl.gz"


def summary(card):
    size = Path(card["language"]["file"]).stat().st_size
    copy = Path(card["pointer"]["file"]).stat().st_size if "pointer" in card else 0
    return dict(
        components=card["components"],
        language_weights=size + copy,
        extra_copy_file=copy,
        deployment=card["weight_bytes"],
        sensor=card["weight_bytes"] - size - copy,
        logical=card["parameters"],
        shelf=False,
    )


@torch.inference_mode()
def measure(arm, pin, parent=None):
    start = time.perf_counter()
    cg = cpu()
    plan = load(pin)
    data, address = sample()
    assert plan["windows"] == address
    rows = get(ROSTER)
    if log(arm).exists() or ledger(arm).exists():
        raise FileExistsError("preserve emissions")
    ref = None
    if arm != "full":
        if not parent or sha(log("full")) != parent:
            raise ValueError("need full measurement")
        full = read(log("full"))
        if full["plan"] != pin or full["choices"] != sha(PREDS):
            raise ValueError("wrong teacher")
        ref = load_file(PREDS)
    else:
        if PREDS.exists() or parent:
            raise FileExistsError("unexpected full teacher file")
    t = time.perf_counter()
    agent, card = restore(VARIANTS[arm])
    restored = time.perf_counter() - t
    try:
        evaluated, decisions = scored(agent.model._session, data["dev"], ref)
        print("language", evaluated["total"], round(evaluated["seconds"], 2), flush=True)
        if arm == "full":
            save_file({k: v.contiguous() for k, v in decisions.items()}, str(PREDS))
        clocks = speed(agent.model._session, data["dev"], decisions)
        print("speed", clocks["cached_per_s"], flush=True)
        answers = []
        for n, case in enumerate(rows, 1):
            answers.append(respond(agent, case))
            if n % 32 == 0:
                print(n, round(time.perf_counter() - start, 3), flush=True)
        out = save_rows(ledger(arm), answers)
    finally:
        agent.close()
    assert load(pin) == plan
    report = dict(
        name=arm,
        plan=pin,
        baseline=parent,
        package=plan["models"][arm],
        invocation=os.environ.get("INVOCATION_ID"),
        n=len(rows),
        cost=summary(card),
        ledger=out,
        seconds=sum(r["elapsed"] for r in answers),
        outputs=sum(len(r["ids"]) for r in answers),
        restore=restored,
        choices=sha(PREDS),
        paired_inputs=ROSTER,
        language=evaluated,
        clock=clocks,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        resources=receipt(cg, start),
    )
    write(log(arm), report)
    print(arm, sha(log(arm)), report["outputs"], report["seconds"], report["resources"])


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2])
    else:
        measure(*sys.argv[1:])
