"""Fixed statements for the independent page and compact readers."""

from pathlib import Path
import os

from research.visual_dialogue import common as c
from research.linked_pages import download

R = Path("research/amount_reader")
A = c.BASE / "amount-reader"
WEIGHTS = Path("models/glyph-stream/amount-reader")
W = Path.home() / ".cache/equisymbol/amount-reader"
LABELS = W / "train.jsonl.gz"
SHAPES = W / "train.u8"
ROSTER = A / "sources.jsonl.gz"
STUDY = "acda09d969b99afae48fe809c8708aba7bcbce2a867f9b0120dfbcf0b0f4cf01"
THEORY = "8a30f29f3788b4cf2d5d6cb17093af10605ac3c237e7e55dbb6f33146cfc37b0"
PROOF = "3c2310a47843d29308b18cf3d9744da40ee8f13b267997757725e1734e0235d4"
SEED = 1200429
FOLDS = ("validation", "test")
ROLES = (
    "sub_total.subtotal_price",
    "sub_total.tax_price",
    "total.total_price",
    "total.cashprice",
    "total.changeprice",
)
FIELDS = (
    "subtotal before tax",
    "tax amount",
    "grand total",
    "cash tendered",
    "change given back",
)
QUESTIONS = tuple(
    f"What is the {field} on the receipt? Return the printed number with punctuation and sign, without currency symbols. If it is missing write ? alone."
    for field in FIELDS
)
FORM = "Read these five amounts from the receipt in order: subtotal before tax, tax amount, grand total, cash tendered, change given back. Write one amount per line. Use the printed digits with their punctuation and sign, without currency symbols. Write ? alone for a missing field. Return exactly five lines and no other words."
SHAPE = (1536, 1024)


def address(stage):
    return A / (stage + ".json")


def begin(stage, gpu=False):
    start = c.start()
    if address(stage).exists():
        raise FileExistsError(stage)
    if not gpu and (
        int(c.cost(start)["memory.max"]) > 8 << 30
        or os.environ.get("CUDA_VISIBLE_DEVICES")
    ):
        raise RuntimeError("CPU work only")
    regs = {
        str(A / "protocol.md"): STUDY,
        str(A / "states.md"): THEORY,
        str(A / "proof.json"): PROOF,
    }
    c.verify(regs)
    assert FORM in (A / "protocol.md").read_text()
    assert QUESTIONS[0].replace(FIELDS[0], "FIELD") in (A / "protocol.md").read_text()
    return start, regs | c.pins(
        [
            R / "study.py",
            R / (stage.split("-")[0] + ".py"),
            "research/formal/AmountReader.lean",
            "research/linked_pages/download.py",
            "research/visual_dialogue/common.py",
            c.M / "ink.py",
        ]
    )


def linked(stage, pin):
    if not pin or len(pin) != 64:
        raise ValueError("A separate SHA-256 is required")
    path = address(stage)
    record = c.read(path, pin)
    assert (
        record["stage"] == stage and record["bindings"][str(A / "protocol.md")] == STUDY
    )
    c.verify(record["bindings"])
    return record, {str(path): pin} | record["bindings"]


def finish(stage, start, b, **kwargs):
    c.verify(b)
    record = dict(stage=stage, bindings=b, cost=c.cost(start), **kwargs)
    digest = c.save(address(stage), record)
    address(stage).chmod(0o644)
    print(stage, digest, round(record["cost"]["wall_s"], 2), flush=True)


def groups(stage, pin):
    record, base = linked(stage, pin)
    rows = list(c.consume(ROSTER, record["roster"]))
    return {
        fold: [r for r in rows if r["split"] == fold] for fold in ("train", *FOLDS)
    }, base | {str(ROSTER): record["roster"]}


def pixels(split):
    """Yield original file bytes, without requesting strings or boxes."""
    from pyarrow.parquet import ParquetFile

    for path in download.paths(split):
        for group in ParquetFile(path).iter_batches(
            batch_size=4, columns=["image"], use_threads=False
        ):
            for r in group.to_pylist():
                yield r["image"]["bytes"]


def annotations(split):
    from pyarrow.parquet import ParquetFile

    for path in download.paths(split):
        for group in ParquetFile(path).iter_batches(
            batch_size=64, columns=["ground_truth"], use_threads=False
        ):
            for r in group.to_pylist():
                yield c.orjson.loads(r["ground_truth"])
