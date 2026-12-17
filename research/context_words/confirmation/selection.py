"""Bind the terminal nominee, reference model and software before any new grade."""

from pathlib import Path
from time import perf_counter
import sys

from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from research.reading_confirmation import selection as original, emit as old
from research.stream_exam_kit import load_rows
from .. import reserve as r, requests as q, grade, emit, drawing, stats

OUT = r.PUBLIC / "selection.json"
FLOW = "8ccde583abd85a5f04676c3824054c86813e52f1485737d702a908227a0acb85"
NOMINEE = "nominee"
REFERENCE = "interaction"


def sources(result):
    if not __debug__ or sha(grade.OUT) != result:
        raise ValueError("A sealed development decision is required")
    row = read(grade.OUT)
    assert row["code"] == {p: sha(p) for p in grade.CODE}
    assert (
        sha(grade.LEDGER) == row["ledger"] and len(list(load_rows(grade.LEDGER, row["ledger"]))) == 512
    )
    restored = drawing.closed(row["drawing"], row["answers"])
    bench = emit.closed(row["answers"])
    decision = row["decision"]
    assert decision == stats.decide(row["primary"], restored)
    model = decision["nominee"]
    assert model in ("direct", "aligned")
    item = bench["models"][model]
    reference = original.sources(FLOW)[original.a.CANDIDATE]
    assert reference["page"] == "flow"
    return {
        REFERENCE: reference,
        NOMINEE: dict(
            inference="runs",
            page="flow",
            release=result,
            archive=row["answers"],
            parameters=item["inventory"]["total"],
            reader=model,
            study=decision["next_trial"],
        ),
    }


def restore(spec, device):
    if spec["release"] == original.FAST_SHA:
        return original.restore(spec, device)
    if sha(grade.OUT) != spec["release"] or sha(emit.OUT) != spec["archive"]:
        raise ValueError("Need the nominated checkpoint")
    status = read(grade.OUT)["decision"]
    assert status["nominee"] == spec["reader"]
    bench = read(emit.OUT)
    model, inventory = emit.load(bench["bindings"], spec["reader"], device)
    assert inventory == bench["models"][spec["reader"]]["inventory"]
    reader = original.cost.t.f.FlowReader(model, capture=device.type == "cuda")
    register = original.stream.base.hash_cells(reader.register)
    assert register == bench["register"]
    return reader, inventory, register, reader.aux_bytes


def choice(plan, result):
    if sha(q.OUT) != plan:
        raise ValueError("Missing the source plan")
    files = [
        *original.stream.CODE,
        *original.cost.t.CODE,
        original.cost.__file__,
        original.__file__,
        *grade.CODE,
        grade.__file__,
        r.PUBLIC / "fresh.md",
        r.PUBLIC / "protocol.md",
        q.__file__,
        old.__file__,
        original.a.__file__,
        *Path(__file__).parent.glob("*.py"),
    ]
    return dict(
        plan=plan,
        result=result,
        methods=sources(result),
        code={str(Path(f).resolve().relative_to(Path.cwd())): sha(f) for f in files},
    )


def verified(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Missing the confirmed choice")
    b = read(OUT)["bindings"]
    assert b == choice(b["plan"], b["result"])
    return b


def main(plan, result):
    t = perf_counter()
    c = cpu()
    if OUT.exists() or any(
        (r.PUBLIC / k).exists() for k in ("fresh-freeze.json", "generator.json", "fresh-result.json")
    ):
        raise FileExistsError("Choose once")
    q.inputs(plan)
    b = choice(plan, result)
    write(OUT, dict(bindings=b, cost=receipt(c, t)))
    print("sealed", b["methods"][NOMINEE]["reader"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
