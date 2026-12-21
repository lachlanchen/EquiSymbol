"""Original questions and physical pages for compact visual memory."""

from pathlib import Path
import os

from research.visual_dialogue import common as c
from research.reading_field import material, study as d

A = c.BASE / "retained-sheet"
W = c.HOME / "retained-sheet"
R = Path("research/retained_sheet")
STATE = Path("models/glyph-stream/retained-sheet/estimator.safetensors")
ARCHIVE = Path.home() / ".cache/equisymbol/retained-sheet"
ROOT = ARCHIVE / "activations"
REQUESTS = ARCHIVE / "requests"
PLAN = "d6947326399d40e90a4d158eaa49e996b761f3d8acb7093e778968062cf59bd0"
PROOF = "a77157d0448a427ace1e9f563b9c94678a5fd969d6a73e6d223c7f41fa150640"
METHOD = "09c517ec0e952b3b39ce4d9b7b6046d1b299837d047eed39e2be3b317427a389"
ORIGINAL = "0bd29d02adede705f01a99ad253a33c2cdff1a163ae44b26847cc18a3a6d4bc0"
SEED = 1200426
N = 1536
CHECK = 512
TIMED = 64
REPEAT = 16
STEPS = 1152
TOL = 1.0e-4
ROSTER = "selection.jsonl.gz"
SCREENS = ("fit", "check")
FILES = ("ledger.jsonl.gz", "packets.zip")


def path(name):
    return A / (name + ".json")


def start(name, gpu=False):
    tick = c.start()
    if path(name).exists():
        raise FileExistsError(path(name))
    if not gpu and (
        os.getenv("CUDA_VISIBLE_DEVICES", "")
        or int(c.cost(tick)["memory.max"]) > 8 << 30
    ):
        raise RuntimeError("CPU-only stage")
    c.check(A / "protocol.md", PLAN)
    c.check(A / "method.md", METHOD)
    c.check(path("proof"), PROOF)
    return tick


def code(*names):
    return c.pins([R / (x + ".py") for x in names])


def source():
    return (
        c.common()
        | d.bind()
        | code("__init__", "study")
        | c.pins(
            [
                A / "protocol.md",
                A / "principle.md",
                path("proof"),
                A / "method.md",
                "research/formal/RetainedSheet.lean",
                "research/visual_dialogue/common.py",
                "research/train_stream_corpus.py",
                *[
                    c.M / (x + ".py")
                    for x in "open_sheet session network prompt surface site_estimator site_budget retained_sheet reading reading_field sightline".split()
                ],
            ]
        )
    )


def load(name, pin):
    if not pin:
        raise ValueError("An external stage pin is required")
    data = c.read(path(name), pin)
    files = data["bindings"]
    if data["stage"] != name or (
        files[str(A / "protocol.md")],
        files[str(A / "method.md")],
        files[str(path("proof"))],
    ) != (PLAN, METHOD, PROOF):
        raise ValueError("Different study")
    c.verify(files)
    return data, files | {str(path(name)): pin}


def publish(name, tick, files, **data):
    c.verify(files)
    report = dict(stage=name, bindings=files, cost=c.cost(tick), **data)
    seal = c.save(path(name), report)
    print(name, seal, round(report["cost"]["wall_s"], 3), flush=True)


def rank(role, x):
    return c.digest(f"{SEED}/{role}/{x}"), x


def choose(rows, transfer=(), n=N, check=CHECK):
    docs = {}
    if len(rows) != len({x["page"] for x in rows}):
        raise ValueError("Repeated training page")
    for key in ("encoded", "pixels"):
        values = {x[key] for x in rows}
        if len(values) != len(rows) or values & {x[key] for x in transfer}:
            raise ValueError("Image repeated across samples")
    for r in rows:
        docs.setdefault(r["document"], []).append(r)
    if len(docs) < n + check:
        raise ValueError("Not enough independent documents")
    by_rank = sorted(docs, key=lambda x: rank("document", x))
    picked = []
    for j, title in enumerate(by_rank[: n + check]):
        r = min(docs[title], key=lambda x: rank("page", x["page"]))
        picked.append(
            dict(
                ordinal=j,
                role="fit" if j < n else "check",
                page=r["page"],
                encoded=r["encoded"],
                pixels=r["pixels"],
                document=c.digest(title),
                index=r["index"],
                question=c.digest(r["question"]),
                id=r["id"],
            )
        )
    return picked


def records(pin):
    sel, _ = load("selection", pin)
    data = list(c.consume(A / ROSTER, sel["roster"]))
    if data != choose(
        material.roster(ORIGINAL, "train"), material.roster(ORIGINAL, "transfer")
    ):
        raise ValueError("Changed sample")
    return data


def images(pin, role):
    if role not in SCREENS:
        raise ValueError("Need a document split")
    subset = {k["page"]: k for k in records(pin) if k["role"] == role}
    for row, data in material.originals(ORIGINAL, "train"):
        rec = subset.pop(row["page"], None)
        if rec is None:
            continue
        if rec["encoded"] != c.digest(data) or rec["question"] != c.digest(
            row["question"]
        ):
            raise ValueError("Changed input")
        yield rec, row, material.picture(data)
    if subset:
        raise ValueError("Incomplete corpus")


def select(plan, method, proof):
    tick = start("selection")
    assert (plan, method, proof) == (PLAN, METHOD, PROOF)
    d.original(ORIGINAL)
    rows = material.roster(ORIGINAL, "train")
    transfer = material.roster(ORIGINAL, "transfer")
    data = choose(rows, transfer)
    assert (len(rows), len(transfer), len({x["document"] for x in rows})) == (
        4096,
        2801,
        2733,
    )
    assert len(data) == N + CHECK and len({x["document"] for x in data}) == len(data)
    pin = c.rows(A / ROSTER, data)
    publish(
        "selection",
        tick,
        source() | c.pins([A / ROSTER]),
        roster=pin,
        original=ORIGINAL,
        pairs=len(rows),
        documents=2733,
        examples=N,
        checks=CHECK,
        transfer=len(transfer),
        repeated_pixels=0,
        repeated_encoded=0,
    )


if __name__ == "__main__":
    import sys

    select(*sys.argv[1:])
