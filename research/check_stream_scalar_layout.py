"""Reconstruct the actual source addresses, line decisions and output images before grading."""

from collections import Counter
from dataclasses import asdict
from time import perf_counter
import sys
from zipfile import ZipFile

from radial import stream_flow as flow
from radial.stream_codec import START, USER, END, ASSISTANT
from radial.stream_selection_base import lexicon
from research import emit_stream_scalar_layout as emitted
from research import verify_stream_reading_transfer as paper
from research.check_stream_scalar import letter
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write

HERE = "research/check_stream_scalar_layout.py"
OUT = emitted.PUBLIC / "confirmation.json"


def versions(model, raw, record, page):
    geometry = record["layout"]
    mask = [k for k, r in enumerate(geometry) if r[1] == "layout" and r[0] is None]
    assert all(len(geometry) == len(v) for v in (raw, record["transcript"]))
    marked = list(raw)
    for j in mask:
        marked[j] = "\n"
    own = flow.read(model, "".join(marked), geometry)
    inherited = flow.read(model, record["transcript"], geometry)
    for k, network in (("own", own), ("camera", inherited)):
        decisions = page[k]
        assert len(network.breaks) == len(decisions)
        for b, row in zip(network.breaks, decisions, strict=True):
            assert row == dict(asdict(b), distribution=list(b.distribution))
            assert b.at in mask and b.choice == max(range(3), key=b.distribution.__getitem__)
    display = {}
    for arm in emitted.ARMS:
        cells = list(raw)
        edits = inherited.breaks if arm in ("camera", "unbroken") else own.breaks
        for b in edits:
            assert geometry[b.at][0] is None and geometry[b.at][1] == "layout"
            cells[b.at] = {"join": "", "space": " "}.get(arm, ("\n", " ", "")[b.choice])
        display[arm] = "".join(cells)
    assert display == page["proposed"]
    return Counter(
        layout=len(mask),
        own=len(own.breaks),
        camera=len(inherited.breaks),
        excluded=sum(x.choice == 2 for x in own.breaks),
        spaces=sum(x.choice == 1 for x in own.breaks),
        kept=sum(x.choice == 0 for x in own.breaks),
        changes=int(display["own"] != display["camera"]),
    )


def prompts(codec, joint, pages, cases):
    model = flow.Model.load(emitted.LINE)
    original = emitted.prior.inputs
    counts = Counter()
    lookup = {(r["id"], r["arm"], r["number"]): r for r in cases}
    assert len(lookup) == len(cases) == 3440
    proposed = {}
    unique = {}
    with ZipFile(emitted.camera.camera.ROOT / "ink.zip") as ink:
        for page, (r, side, x, meta) in zip(pages, emitted.inputs(), strict=True):
            k = page["file"]
            assert (page["id"], page["lang"], page["edition"], k, page["source"]) == (
                r["id"],
                r["lang"],
                side,
                x["address"],
                x["source"],
            )
            raw = "".join(map(letter, x["digits"]))
            packet = original.authenticated(joint, ink.read(k), k)
            assert len(raw) == len(packet) and packet.fingerprint == x["source"]
            counts.update(versions(model, raw, meta, page))
            for j, q in enumerate(r["questions"]):
                last = "\n" + (
                    "Answer briefly using the passage." if r["lang"] == "en" else "请根据原文简短回答。"
                )
                for arm, value in page["proposed"].items():
                    fields = [value, "\n", q, last]
                    if arm == "unbroken":
                        fields = ["".join(fields)]
                    body = [a for field in fields for a in codec.encode(field)]
                    prompt = [START, USER] + body[-972:] + [END, ASSISTANT]
                    case = lookup.pop((r["id"], side + "-" + arm, j))
                    assert (
                        case["task"] == "read"
                        and prompt == case["ids"]
                        and case["lost"] == max(len(body) - 972, 0)
                    )
                    name = case["answer"]
                    assert proposed.setdefault(name, prompt) == prompt
                    assert unique.setdefault(tuple(prompt), name) == name
    assert not lookup and len(unique) == len(proposed)
    return proposed, counts


def main(pin):
    t = perf_counter()
    root = cpu()
    if not __debug__ or OUT.exists():
        raise ValueError("First verification only")
    _, pages, cases, replies = emitted.verify(pin)
    codec, joint = lexicon()
    table, trace = prompts(codec, joint, pages, cases)
    seen = set()
    cells = 0
    with ZipFile(emitted.FOLDER / "pixels.zip") as output:
        for r in replies:
            assert r["task"] == "read"
            cells += paper.check_reply(
                output, joint.alphabet, joint, r | dict(prompt=table.pop(r["key"]))
            )
            seen.add(r["wire"])
        assert sorted(output.namelist()) == sorted(seen)
    assert not table
    write(
        OUT,
        dict(
            native=pin,
            script=sha(HERE),
            pages=len(pages),
            calls=len(cases),
            distinct=len(replies),
            wires=len(seen),
            cells=cells,
            geometry=trace,
            cost=receipt(root, t),
        ),
    )
    print(sha(OUT), trace, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
