"""Replay the first complete page of questions per collection via the product.

First in the original source order, regardless of lookup success or answer.
Keep the sheet, raw words and drawings on this workstation only.
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import sys
from PIL import Image
import torch
import cv2
from equisymbol import ilm_reader, learned_marks
from equisymbol.visual_dialogue import exchange, reading, print_run, ink
from radial.stream_folio import png
from research.reading_rotation.precision import fixed
from research.visual_library.ledger import picture
from research.inline_glyphs import choose
from research.follow_ink import machine
from research.visual_dialogue import common as c
from . import study as s


def cases(result):
    spec = s.read("sealed", result["sealed"])
    record = s.read("write", spec["write"])
    orig = choose.source(s.REQUESTS, "review")
    seen = {}
    for i, row in enumerate(orig):
        if row["pool"] in seen:
            continue
        idx = i // 8
        block = record["blocks"][idx]
        assert block["offset"] == 8 * idx
        root = s.W / "answers" / f"{idx*8:03d}"
        archive = list(c.consume(root / "sequences.jsonl.gz", block["rows"]))[i % 8]
        assert archive["source"]["rank"] == row["rank"] and len(archive["turns"]) == 6
        seen[row["pool"]] = (i, row, archive)
    assert len(seen) == 2
    return seen


def verify(mode, orig, info, files):
    expected = orig["methods"][mode]["actual"]
    first = sha256(files["title.eqg"]).hexdigest() == orig["title"]["packet"]
    with Image.open(BytesIO(files["question.png"])) as image:
        same = ink.visual_hash(image) == orig["question"]
    ready = bool(info["answer"])
    record = dict(
        request_matches=same,
        lookup_matches=first,
        archive_available=expected is not None,
        status_matches=info["status"] == orig["status"],
        emitted=ready,
        followup=(info["followup"] or {}).get("status"),
    )
    if ready:
        marks = reading.opaque(files["answer.eqg"])
        with Image.open(BytesIO(files["answer.png"])) as proof:
            assert print_run.recover(proof, info["answer"]["boxes"]) == marks
        a = info["answer"]["aligned"]
        if "drawings.eqg" in files:
            prefix = reading.opaque(files["drawings.eqg"])
            assert tuple(marks.cells[k["cell"]] for k in a) == prefix.cells
            if record["followup"] == "written":
                assert files["followup/prefix.eqg"] == files["drawings.eqg"]
                assert (
                    reading.opaque(files["followup/answer.eqg"]).cells[: len(a)]
                    == prefix.cells
                )
        record["drawings"] = len(a)
    if expected is not None and ready:
        ref = expected["answer"]
        record.update(
            packet_matches=info["files"]["answer.eqg"] == ref["packet"],
            stop_matches=info["answer"]["stop"] == ref["record"]["stop"],
            all_steps_match=c.orjson.loads(
                c.orjson.dumps(info["answer"]["trace"]["record"])
            )
            == ref["record"],
            fallback_matches=info["rank_fallback"] == expected["fallback"],
        )
    return record


def main(pin):
    fixed()
    cv2.setNumThreads(1)
    t = s.begin("use", True)
    assert pin == learned_marks.RECOUNT
    recount = s.read("recount", pin)
    report = s.read("result", recount["result"])
    sample = cases(report)
    outdir = s.W / "deployment"
    assert not outdir.exists()
    sources = s.bind(
        s.R / "use.py",
        s.path("recount"),
        s.path("result"),
        *[
            Path("equisymbol") / (k + ".py")
            for k in ("ilm_reader", "ilm_memory", "learned_marks", "visible_prefix")
        ],
        *[
            c.M / (k + ".py")
            for k in ("reading_edition", "glyph_citations", "print_run", "exchange")
        ],
    )
    first = machine.sample(0)
    rows = []
    with TemporaryDirectory(dir=s.W) as tmp, ilm_reader.opened("0", shelf=True) as app:
        stage = Path(tmp) / "deployment"
        for mode in ("index", "page"):
            reader = learned_marks.Reader(app, mode)
            for pool, (i, source, archive) in sample.items():
                for j, (q, orig) in enumerate(
                    zip(source["questions"], archive["turns"], strict=True)
                ):
                    assert q["question"] == orig["question"]
                    value = png(picture(q))
                    follow = (
                        "Describe one visible feature of these marks."
                        if j == 0
                        else None
                    )
                    start = monotonic()
                    record, files = reader.issue(value, shelf=True, follow=follow)
                    seconds = monotonic() - start
                    root = stage / f"{mode}-{i}-{j}"
                    exchange.save(root, record, files)
                    check = verify(mode, orig, record, files)
                    rows.append(
                        dict(
                            arm=mode,
                            collection=pool,
                            source_ordinal=i,
                            ask=j,
                            seconds=seconds,
                            check=check,
                            receipt=c.digest((root / "reply.json").read_bytes()),
                        )
                    )
                    print(mode, i, j, round(seconds, 3), flush=True)
            del reader
        usage = app.about
        stage.rename(outdir)
    final = machine.sample(0)
    assert len(rows) == 24
    intact = sum(
        all(y for k, y in r["check"].items() if k.endswith(("_match", "_matches")))
        and r["check"]["archive_available"] == r["check"]["emitted"]
        for r in rows
    )
    gpu = dict(
        allocated_peak=torch.cuda.max_memory_allocated(),
        reserved_peak=torch.cuda.max_memory_reserved(),
        initial=first,
        final=final,
        whole_board_j=machine.consumed(first, final),
    )
    s.publish(
        "use",
        t,
        sources,
        recount=pin,
        rows=rows,
        exact=intact,
        calls=len(rows),
        followups=sum(r["check"]["followup"] == "written" for r in rows),
        gpu=gpu,
        system_parameters=usage["parameters"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
