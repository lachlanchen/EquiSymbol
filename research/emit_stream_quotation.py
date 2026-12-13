"""Seal both supplied and autonomously addressed pages before opening the quotation key."""

from __future__ import annotations
import base64
import os
import sys
import time
import torch
from radial.stream_unified import Model
from radial.stream_dialogue import Turn, encode_turn, split_request
from radial.stream_indication import consult, restore as titles
from radial.stream_excerpt import Book, restore
from radial.stream_quotation import MODES
from radial.stream_folio import Folio
from radial.stream_output import output
from radial.stream_weave import Bank
from radial.stream_exchange import dumps, loads
from research.emit_stream_entry_pairs import native_record, native_prefix, BUDGET
from research.package_stream_chat import checked, DEPLOY
from research.stream_shelf import reader
from research.stream_exam_kit import save_rows, load_rows
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_quotation import CHOICE, verify, secure
from research.train_stream_spot import CHOICE as FIND, valid
from research.stream_quotation_data import SELECTION
from research.stream_quotation_panel import mark, read_inputs, SEAL, digest, PUB, PRIVATE
from research.stream_legend import write, read, sha

FREEZE = PUB / "freeze.json"
SPOT = "2f6b48b2f88fa50fac9dfddcf33cce763b804cfb0c9ce2e59dda164ed997662d"
BACKBONE = "731e0e21ccaf0ccb2af08dc2229649c5fc803c1b70058784c5fe3d49798bf390"
CONDITIONS = ("supplied", "automatic", "exchanged", "marked", "donor")
NATIVE = CONDITIONS[:2]
BOUND = (
    "research/emit_stream_quotation.py",
    "research/emit_stream_entry_pairs.py",
    "radial/stream_quotation.py",
    "radial/stream_indication.py",
    "radial/stream_spot.py",
    "radial/stream_excerpt.py",
    "radial/stream_dialogue.py",
    "radial/stream_output.py",
    "radial/stream_tape.py",
    "radial/stream_exchange.py",
    "research/stream_legend.py",
)


def settings(panel, spot, choice):
    if not __debug__ or panel != SELECTION or spot != SPOT or sha(FIND) != spot or sha(CHOICE) != choice:
        raise ValueError("Check all external releases")
    a = read(CHOICE)
    fixed = a["binding"]
    assert fixed == secure(fixed["data"], fixed["audit"])
    assert fixed["code"]["research/train_stream_quotation.py"] == sha(
        "research/train_stream_quotation.py"
    )
    models = {k: verify(k, a["runs"][k]) for k in MODES}
    assert a["selected"] == min(MODES, key=lambda k: models[k]["loss"])
    assert all(r["binding"] == fixed for r in models.values())
    loc = read(FIND)
    t = loc["selected"]
    log = valid(t, loc["fits"][t])
    assert loc["loss"][t] == log["nats"] == min(loc["loss"].values())
    exposed = checked(BACKBONE)
    assert len(read_inputs(panel)) == len(read(SEAL)["cases"]) == 170
    return dict(
        panel=panel,
        title=spot,
        title_mode=t,
        release=choice,
        selected=a["selected"],
        model=BACKBONE,
        card=exposed["package"],
        code={k: sha(k) for k in BOUND},
    )


def wire(j, cells):
    if cells is None:
        return None
    packet = dumps(j.encode(cells))
    restored = j.read(loads(packet, j))
    assert all(x == y == 0 for x, y in restored.errors)
    if any(
        (a.width, a.height, a.rgba) != (b.width, b.height, b.rgba)
        for a, b in zip(cells.cells, restored.cells.cells, strict=True)
    ):
        raise ValueError("Lost physical cells")
    return base64.b64encode(packet).decode()


def opened(expected, device):
    a, _ = Model.load(DEPLOY, device=device, expected=expected, with_shelf=False)
    try:
        a.model.shelf = reader("test", pictures=False)
        if a.model.shelf.identity != read(SEAL)["test"]:
            raise ValueError("Wrong consultation shelf")
    except BaseException:
        a.close()
        raise
    return a


def observed(a, item, meta):
    i = item["i"]
    shelf = a.model.shelf
    convert = a.joint.alphabet.spelling.render
    doc = shelf.lookup(item["title"])
    assert digest(doc.head) == meta["head"] and doc.group == meta["family"]
    assert doc.text() == item["page"] and i == meta["i"]
    natural = convert(item["page"].encode())
    alternate = convert(item["exchanged"].encode())
    donor = convert(item["donor"].encode())
    cells = list(natural.cells)
    for j, location in enumerate(item["marks"]):
        glyph = mark(i, j)
        assert glyph.digest == meta["questions"][j]["mark"] and glyph.text is None
        cells[location] = glyph
    damaged = Folio(tuple(cells))
    assert (
        natural.fingerprint == meta["original"]
        and alternate.fingerprint == meta["exchanged"]
        and damaged.fingerprint == meta["marked"]
    )
    assert len(item["questions"]) == 2
    for q, h in zip(item["questions"], meta["questions"], strict=True):
        assert digest(q) == h["question"]
    return doc, dict(supplied=natural, exchanged=alternate, marked=damaged, donor=donor)


def issue(a, q, doc, literal):
    model = a.model
    codec = model.codec
    address = encode_turn(codec, Turn("lookup", literal, "entry"))[1:]
    assert split_request(codec, address) == (literal, "entry")
    ids, mask = native_prefix(codec, q.query.view.text, address, doc)
    if len(ids) + BUDGET > model.language.cfg.context:
        raise ValueError("Untruncated response required")
    raw = model.decoder.generate(ids, mask, requests=False, limit=BUDGET, wire=True)
    bank = Bank.empty().include(q.seen.folio).page(doc, model.shelf)
    answer = output(a.channel, raw.ids, raw.stop, bank=bank)
    return dict(
        reply=native_record(answer, raw, ids, mask), reconstructed=wire(a.joint, answer.drawing.surface)
    )


def encode(a, locator, books, doc, documents, question):
    # Only the actual questions and original pages or their interventions enter the models.
    start = time.perf_counter()
    q = a.see(question)
    assert q.query.view.text == question
    loc = consult(a, locator, q)
    timing = dict(address=time.perf_counter() - start)
    hit = loc.page
    same = bool(hit and hit.head == doc.head)
    second = (
        documents["supplied"]
        if same
        else (a.joint.alphabet.spelling.render(hit.text().encode()) if hit else None)
    )
    sources = {**documents, "automatic": second}
    evidence = dict(
        ask=wire(a.joint, q.query.folio),
        title=wire(a.joint, loc.title.result.visual),
        trace=loc.title.trace(True),
        literal=loc.literal,
        found=hit.head if hit else None,
        shared=same,
        pixel_sources={k: f.fingerprint if f else None for k, f in sources.items()},
    )
    outputs = {}
    for cond in CONDITIONS:
        t = time.perf_counter()
        source = sources[cond]
        record = {}
        if cond == "automatic" and same:
            record = dict(reuse="supplied")
        else:
            for k, book in books.items():
                s = time.perf_counter()
                y = book.quote(q.query.folio, source)
                timing[cond + "/" + k] = time.perf_counter() - s
                record[k] = dict(trace=y.trace(), wire=wire(a.joint, y.visual))
        if cond in NATIVE and not (cond == "automatic" and same and loc.literal == doc.head):
            s = time.perf_counter()
            current = doc if cond == "supplied" else hit
            if current is None:
                record["native"] = dict(missing=True)
            else:
                record["native"] = issue(a, q, current, doc.head if cond == "supplied" else loc.literal)
            timing[cond + "/native"] = time.perf_counter() - s
        outputs[cond] = record
        timing[cond] = time.perf_counter() - t
    return dict(input=evidence, outputs=outputs, cost=timing)


def files(i):
    if i not in range(170):
        raise ValueError("Unexpected request")
    f = PRIVATE / "predictions" / f"{i:03}.jsonl.gz"
    return f, f.with_suffix(".seal")


def stored(i, run, expected):
    path, note = files(i)
    if sha(note) != expected:
        raise ValueError("Unexpected response digest")
    rec = read(note)
    assert rec["run"] == run and rec["ordinal"] == i and rec["owner"]
    v = list(load_rows(path, rec["file"]))
    assert len(v) == 2
    for reply in v:
        assert tuple(reply["outputs"]) == CONDITIONS
        for c, item in reply["outputs"].items():
            if "reuse" in item:
                assert c == "automatic" and item["reuse"] == "supplied" and reply["input"]["shared"]
            else:
                for k in MODES:
                    assert item[k]["wire"] and item[k]["trace"]
                if c in NATIVE:
                    assert "native" in item
    return v


@torch.inference_mode()
def main(panel, spot, choice):
    assert not FREEZE.exists()
    t = time.perf_counter()
    binding = settings(panel, spot, choice)
    owner = os.environ["INVOCATION_ID"]
    rows = read_inputs(panel)
    cases = read(SEAL)["cases"]
    receipts = []
    with job(0.74) as gpu:
        assert gpu.world == 1
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        a = opened(binding["card"], gpu.device)
        try:
            locator = titles(spot, device=gpu.device)
            models = {
                k: Book(
                    a, locator, restore(choice, a.joint.alphabet.spelling, mode=k, device=gpu.device)
                )
                for k in MODES
            }
            for i, (x, m) in enumerate(zip(rows, cases, strict=True)):
                path, stamp = files(i)
                if not stamp.exists():
                    doc, documents = observed(a, x, m)
                    assert documents["donor"].fingerprint == cases[m["donor"]]["original"]
                    records = [encode(a, locator, models, doc, documents, q) for q in x["questions"]]
                    write(
                        stamp, dict(run=binding, ordinal=i, file=save_rows(path, records), owner=owner)
                    )
                receipts.append(sha(stamp))
                stored(i, binding, receipts[-1])
                if i == 0 or (i + 1) % 10 == 0:
                    print(i + 1, round(time.perf_counter() - t, 2), flush=True)
        finally:
            a.close()
        assert settings(panel, spot, choice) == binding
        cost = resources(t)
        assert not cost["swap"] and cost["allocated"] <= 18 * 2**30
        write(FREEZE, dict(inputs=binding, observations=receipts, resources=cost, owner=owner))
        print("release", sha(FREEZE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
