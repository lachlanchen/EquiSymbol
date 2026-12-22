"""External pins and stage boundaries. A file appearing locally is not a score."""

from pathlib import Path
import os
from . import source as s
from .source import c, A, W, R, POOL
from equisymbol.visual_dialogue import learned_return as policy

INK = "50a78febd052017cf887d1a77949440996110cee3c16d6a888d16a6ea828b54e"
PROOF = "02e6283d5f203f8f97c345c3298bef4874a54417183ea5bc8af3425690af95e4"
METHOD = "7cd4c4019a4d464169105987e9b06302e00d51001482da7091567f0fe8f30a18"
PRINTED = "61e663557263f01950c0d0a68a07534ed674031e74202c7b8e6b3dc26f8a9f0f"
PINS = {
    str(A / "protocol.md"): s.fetch.PLAN,
    str(A / "method.md"): METHOD,
    str(A / "proof.json"): PROOF,
    str(A.parent / "ink-prediction/fit-ink.json"): INK,
    str(s.OLD / "fit.json"): PRINTED,
}
BLOCK = 32
PHASES = ("trial", "learn", "fit", "read", "online", "sealed", "result", "recount")
COMPARE = ("full", "unchecked", "blank", "blind", "first", "detail", "local")
PREDICT = ("full", "blank", "blind")
HELD = POOL[1:]


def path(stage):
    if stage not in PHASES:
        raise ValueError(stage)
    return A / (stage + ".json")


def read(stage, pin):
    if not pin:
        raise ValueError("Need the prior release hash")
    data = c.read(path(stage), pin)
    if data["stage"] != stage or not PINS.items() <= data["bindings"].items():
        raise ValueError("Study mismatch")
    c.verify(data["bindings"])
    return data


def start(stage, gpu=False):
    os.umask(0o077)
    t = c.start()
    if (
        os.getenv("CUDA_VISIBLE_DEVICES", "") != ("0" if gpu else "")
        or int(c.cost(t)["memory.max"]) > (20 if gpu else 12) << 30
    ):
        raise ValueError("Incompatible host")
    if path(stage).exists():
        raise FileExistsError(stage)
    if W.stat().st_mode & 0o077:
        raise ValueError("Private archive required")
    c.verify(PINS)
    return t


def binding(pop, *names):
    name = c.read(A / "proof.json", PROOF)
    if name["count"] != 20:
        raise ValueError("Wrong Lean development")
    for f, d in name["modules"].items():
        c.check(f, d["source"])
    built = Path("models/glyph-stream")
    pack = s.evidence(pop)
    files = [
        *PINS,
        *name["modules"],
        s.pub(),
        R / "study.py",
        *[
            c.M / (m + ".py")
            for m in (
                "change_observations",
                "reconsider",
                "learned_return",
                "answer_region",
                "ink_writer",
                "surface",
                "reading_field",
                "reading",
                "sightline",
                "shared_reader",
                "prompt",
                "print_location",
                "regional_evidence",
                "search_ink",
                "glyph_query",
                "word_vision",
                "network",
            )
        ],
        *[
            Path("equisymbol") / (f + ".py")
            for f in (
                "quote_print",
                "answer_with_region",
                "find_print",
                "sightline",
                "sightline_model",
                "glyph_search_release",
                "visible_reply",
            )
        ],
        "research/answer_region/writer.py",
        "research/answer_region/study.py",
        "research/follow_ink/machine.py",
        "research/stream_runtime.py",
        built / "ink-prediction/ink.safetensors",
        built / "printed-address/distribution.safetensors",
        *[
            built / "glyph-reentry" / (k + ".safetensors")
            for k in ("detector", "matcher")
        ],
        *[s.EYE / (k + ".json") for k in ("detector", "matcher")],
        *names,
    ]
    return pack, pack["bindings"] | c.pins(files)


def save(t, stage, b, **kwargs):
    c.verify(b)
    dest = path(stage)
    record = dict(stage=stage, bindings=b, cost=c.cost(t), **kwargs)
    pin = c.save(dest, record)
    dest.chmod(0o644)
    print(stage, pin, round(c.cost(t)["wall_s"], 2), flush=True)


def models(rec):
    obj = {k: policy.Policy.load(k, rec["files"][k]) for k in ("full", "blind")}
    obj["blank"] = obj["full"]
    return obj


def files(rec):
    return [
        c.check(policy.DIR / (k + ".json"), rec["files"][k]) for k in ("full", "blind")
    ]


def code(value):
    return c.digest(c.orjson.dumps(value, option=c.orjson.OPT_SORT_KEYS))


def identity(x):
    return dict(
        split=x["split"],
        ordinal=x["ordinal"],
        rgb=x["rgb"],
        id=x["id"],
        raw=x["raw"],
        question=c.digest(x["question"]),
    )


def part(stage, tag, first):
    return W / stage / tag / f"{first:05d}.jsonl.gz"


def numblocks(n):
    return range(0, n, BLOCK)


def records(stage, tag, info, examples):
    blocks = info["parts"][tag]
    if [x["first"] for x in blocks] != list(numblocks(len(examples))):
        raise ValueError("Wrong partition")
    for block in blocks:
        i = block["first"]
        dest = part(stage, tag, i)
        rows = list(c.consume(dest, block["file"]))
        expected = examples[i : i + BLOCK]
        if [identity(x) for x in expected] != [r["input"] for r in rows] or any(
            r["study"] != info["run"] for r in rows
        ):
            raise ValueError("Missing question or crossed files")
        yield from rows
