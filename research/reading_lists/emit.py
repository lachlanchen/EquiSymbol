"""One dense rate recovery, four decisions and complete cut-level capture."""

from dataclasses import asdict
import sys
import orjson
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipInfo, ZipFile
from collections import Counter

import torch
import numpy as np
from equisymbol import list_reader as app, list_choice as policy
from research.answer_sets import emit as original, pictures
from . import study as s
from .study import old, c

LEDGER = "outputs.jsonl.gz"
PACKET = "physical.zip"


def files():
    return [
        *original.files(),
        s.R / "emit.py",
        s.E / "list_reader.py",
        s.E / "list_choice.py",
        "tests/test_list_choice.py",
    ]


def encode(answer, part):
    src, shown = answer.packets()
    assert (answer.left, answer.right) == (part.start, part.end)
    assert len(src.ink) == len(shown.ink) == answer.right - answer.left
    blobs = {c.digest(q.payload): q.payload for q in (src, shown)}
    info = dict(
        start=answer.left,
        stop=answer.right,
        original=c.digest(src.payload),
        display=c.digest(shown.payload),
        kind="quote",
        word=None,
        probability=float(answer.probability),
        length=len(src.ink),
        symbols=len(shown.addresses),
        boxes=None if answer.boxes is None else np.asarray(answer.boxes).tolist(),
        text=None if shown.unidentified else "".join(shown.characters),
        unreadable=len(shown.unidentified),
    )
    return info, blobs


def visit(net, req, prev, archive, save):
    assert prev["source"] == (None if req is None else list(map(c.digest, req)))
    if req is None:
        assert prev["error"] == "unsupported" and prev["answer"] is None
        return dict(error=prev["error"], answer=None, elapsed=None)
    tic = perf_counter()
    state = net.ask(*req)
    eyes = perf_counter() - tic
    failure = None
    try:
        result = app.decode(state)
    except policy.BudgetExceeded as ex:
        failure = str(ex)
    estimates = perf_counter() - tic - eyes
    files = {}
    items = []
    if failure is None:
        for a, r in zip(result.answers, result.policy.ranking, strict=True):
            row, blobs = encode(a, r)
            files.update(blobs)
            items.append(dict(row, n=state.page))
        assert tuple((p.left, p.right) for p in result.select("mode")) == tuple(
            (x.left, x.right) for x in state.items
        )
    elapsed = perf_counter() - tic

    # Only after prediction, authenticate all of the original retained data.
    def compare(blob):
        h = c.digest(blob)
        assert archive.read(h) == blob
        return h

    mode = original.response(state, compare)
    before = prev["answer"]
    assert not prev["error"] and before
    assert set(before) == set(mode)
    assert all(
        orjson.dumps(mode[k], option=orjson.OPT_SORT_KEYS)
        == orjson.dumps(before[k], option=orjson.OPT_SORT_KEYS)
        for k in mode
        if k != "timings"
    )
    for name, blob in files.items():
        assert name == save(blob)
    address = save(state.proposal.astype("<f8", copy=False).tobytes())
    if failure is None:
        picked = sorted(
            items[: result.policy.sizes["mode"]], key=lambda x: (x["start"], x["stop"])
        )
        assert picked == mode["items"]
        answer = dict(policy=asdict(result.policy), items=items)
    else:
        answer = None
    return dict(
        answer=answer,
        n=state.page,
        prompt=state.prompt,
        cut=mode["cut"],
        error=failure,
        eyes=eyes,
        choice=estimates,
        elapsed=elapsed,
        rates=address,
    )


def main(stock_pin):
    assert stock_pin == s.READ and __debug__
    t, b = s.begin("read", *files(), gpu=True)
    meter = s.energy.energy()
    prior = old.read("read-pooled", stock_pin)
    verify = old.read("seal", s.STOCK)
    assert verify["verified"] and verify["runs"]["pooled"] == stock_pin
    book, fits, camera = original.inputs(
        prior["pictures"], prior["first"], prior["pooled"]
    )
    data = list(old.rows(book, pictures.INDEX))
    assert book["questions"] == len(data) == 4634
    fit = fits["pooled"]
    name = "pooled.safetensors"
    tick = perf_counter()
    net = original.product.Reader.restore(
        old.file(fit, name),
        expected=fit["files"][name],
        joint=original.previous.RELEASE,
        camera=camera,
        device="cuda",
        graphs=True,
    )
    torch.cuda.synchronize()
    restore = perf_counter() - tick
    assert (
        dict(model=fit["files"][name], joint=original.previous.RELEASE, camera=camera)
        == prior["weights"]
    )
    logs = {}
    outputs = {}
    seen = set()

    def emit(f):
        with ZipFile(old.file(book, pictures.PAPER)) as z, ZipFile(
            old.file(prior, original.packet("pooled"))
        ) as retained, ZipFile(f, "w", allowZip64=True) as archive:

            def save(blob):
                h = c.digest(blob)
                if h not in seen:
                    archive.writestr(
                        ZipInfo(h), blob, compress_type=ZIP_DEFLATED, compresslevel=1
                    )
                    seen.add(h)
                    assert f.tell() < 14.5 * (1 << 30)
                return h

            def generate():
                counts = {k: Counter() for k in pictures.VIEWS}
                wall = {k: [] for k in counts}
                base = {k: [] for k in counts}
                choose = {k: [] for k in counts}
                for (item, passage, prompt), prev in zip(
                    pictures.pairs(data),
                    old.rows(prior, original.listing("pooled")),
                    strict=True,
                ):
                    k = item["mode"]
                    assert item == {j: prev[j] for j in item}
                    req = pictures.material(z, passage, prompt, k)
                    row = visit(net, req, prev, retained, save)
                    v = counts[k]
                    v["records"] += 1
                    if req is not None:
                        wall[k].append(row["elapsed"])
                        base[k].append(row["eyes"])
                        choose[k].append(row["choice"])
                        v["rates"] += row["n"] * 96
                    if row["error"]:
                        v["missing"] += int(req is None)
                        v["budget"] += int(req is not None)
                    else:
                        decision = row["answer"]["policy"]
                        v["answers"] += 1
                        v["classes"] += decision["types"]
                        for key, count in decision["sizes"].items():
                            v[key + "/returned"] += count
                            v[key + "/empty"] += int(count == 0)
                    if item["ordinal"] % 250 == 0:
                        print(
                            k,
                            item["ordinal"],
                            v["records"],
                            v["budget"],
                            round(f.tell() / 1e6),
                            flush=True,
                        )
                    yield dict(**item, **row, source=prev["source"])
                for k, h in counts.items():
                    assert (
                        h["records"] == 4634
                        and h["rates"] == 96 * verify["counts"]["pooled"][k]["sites"]
                    )
                    assert h["missing"] == verify["counts"]["pooled"][k]["missing"]
                    logs[k] = dict(
                        counts=dict(h),
                        elapsed=original.describe(wall[k]),
                        reader=original.describe(base[k]),
                        decision=original.describe(choose[k]),
                    )

            outputs[LEDGER] = c.rows(s.W / LEDGER, generate())

    outputs[PACKET] = c.install(s.W / PACKET, emit)
    sizes = {k: (s.W / k).stat().st_size for k in outputs}
    assert sum(sizes.values()) < 14.8 * (1 << 30)
    s.finish(
        "read",
        t,
        b,
        board=meter,
        weights=prior["weights"],
        restore=restore,
        logs=logs,
        files=outputs,
        bytes=sizes,
        packets=len(seen),
        prior=stock_pin,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
