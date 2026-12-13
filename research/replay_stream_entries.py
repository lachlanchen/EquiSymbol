"""After the frozen evaluation, check the shipped CPU path and diagnose page proposals."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import resource
import subprocess
import sys
import time
from statistics import median
import tempfile
import fitz
import numpy as np

from radial.stream_dictionary import Reader, restore, winner, DECISION, ink_query
from radial.stream_entry_vision import Proposal
from radial.stream_entry_pixels import FORMS, cut
from radial.stream_exchange import loads
from radial.stream_folio import png
from research.stream_legend import sha, read, write
from research.stream_entry_inventory import BOOKS, PUBLIC, original, fingerprint, source
from research.reserve_stream_entries import SUBSET, RESERVE
from research.questions_stream_entry import INBOX, REQUEST, query
from research.grade_stream_entries import RESULT
from research.emit_stream_entries import results
from research.audit_stream_entries import FINAL
from research.emit_stream_inline import cpu, receipt

OUTPUT = PUBLIC / "deployment.json"


def probe(dir, uid, im, condition, q, decision, reader, expect, source_id, summary):
    folder = dir / uid
    folder.mkdir()
    src = folder / "page.png"
    src.write_bytes(png(im))
    argv = [
        sys.executable,
        "-m",
        "radial.stream_dictionary",
        str(src),
        "--decision",
        decision,
        "--out",
        str(folder),
    ]
    if isinstance(q, str):
        argv.extend(("--word", q))
    else:
        inp = folder / ("query.jpg" if condition == "photo" else "query.eqg")
        inp.write_bytes(q)
        argv.extend(("--drawing", str(inp)))
    start = time.perf_counter()
    run = subprocess.run(argv, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    seconds = time.perf_counter() - start
    r = read(folder / "answer.json")
    assert run.stdout and r["decision"] == decision and r["arm"] == reader.model.kind
    warm = []
    for _ in range(5):
        t = time.perf_counter()
        z = reader.ask(im, q)
        warm.append(time.perf_counter() - t)
    assert z.status == r["status"] and z.position == r["position"]
    assert z.score == r["similarity"]
    if z.region:
        eqg = (folder / "answer.eqg").read_bytes()
        section = z.region
        assert section.exchange(reader.joint) == eqg
        assert r["files"]["answer.eqg"] == sha256(eqg).hexdigest()
        assert png(section.image()) == (folder / "answer.png").read_bytes()
        assert (folder / "heading.png").read_bytes() == z.heading_png
        assert reader.joint.read(loads(eqg, reader.joint)).cells.fingerprint == section.cells.fingerprint
    else:
        assert not r["files"]
    frozen = expect["candidates"][source_id] if source_id is not None else None
    agree = r["files"] == frozen["sha256"] if frozen else not r["files"]
    summary.append(
        dict(
            cold=seconds,
            warm_median=median(warm),
            answered=bool(z.region),
            frozen_pixel_agreement=agree,
            mode=condition,
        )
    )


def replay(pin):
    tic = time.perf_counter()
    cg = cpu()
    assert __debug__ and sha(FINAL) == pin and not OUTPUT.exists()
    report = read(FINAL)
    assert sha(RESULT) == report["result"]
    state = read(RESULT)
    assert sha(DECISION) == state["decision"] and sha(REQUEST) == state["challenge"]
    assert sha(RESERVE) == read(REQUEST)["selection"]
    loading = time.perf_counter()
    reader = Reader.load(state["decision"])
    warmload = time.perf_counter() - loading
    models = [reader.model]
    alternate = "free" if reader.model.kind == "balanced" else "balanced"
    models.append(restore(alternate, state["fits"][alternate]))
    chosen = reader.model.kind + "/both"
    rows = []
    ticks = []
    counts = defaultdict(Counter)
    comparison = Counter()
    first = set()
    for part in ("dev", "test"):
        ledger = SUBSET / (part + ".json")
        assert sha(ledger) == read(RESERVE)["ledgers"][part]
        dev = read(DECISION)
        freeze = PUBLIC / (part + "-freeze.json")
        assert sha(freeze) == (dev if part == "dev" else state)["freeze"]
        root = results(part)
        for f, h in read(freeze)["files"].items():
            assert sha(root / f) == h
        key = INBOX / part / "key.json"
        assert sha(key) == read(REQUEST)[part]["files"]["key.json"]
        keys = read(key)
        saved = read(root / "scores.json")
        with tempfile.TemporaryDirectory(dir=SUBSET) as tmp, ExitStack() as stack:
            docs = {b: stack.enter_context(fitz.open(source(b))) for b in BOOKS}
            for n, (p, res) in enumerate(zip(read(ledger), saved, strict=True)):
                b = p["book"]
                im = original(docs[b][p["page"] - 1]).convert("RGBA")
                assert fingerprint(im.convert("L")) == p["pixels"] == res["pixels"]
                questions = []
                fields = []
                for uid in res["ids"]:
                    detail = keys[uid]
                    row = p["rows"][detail["row"]]
                    k = detail["method"]
                    word = row["word"] if detail["case"] == "present" else row["missing"]["word"]
                    q = query(word, k, reader.joint)
                    assert sha256(q.encode() if isinstance(q, str) else q).hexdigest() == detail["input"]
                    questions.append(q)
                    fields.append(ink_query(q, reader.joint))
                t0 = time.perf_counter()
                indexed = reader.index(im)
                current = reader.scores(indexed, fields)[chosen]
                ticks.append(time.perf_counter() - t0)
                annotated = tuple(Proposal(1.0, tuple(r["left"]), tuple(r["right"])) for r in p["rows"])
                supplied = reader.use(im, annotated)
                choices = reader.scores(supplied, fields, models)
                for i, uid in enumerate(res["ids"]):
                    taken = keys[uid]
                    k = taken["method"]
                    true = taken["case"] == "present"
                    group = f"{part}/{b}/{k}"
                    for law, scores in choices.items():
                        summary = counts[group + "/" + law]
                        best = winner(scores[i], annotated)
                        decision = scores[i][best] >= state["cutoffs"][law]
                        if true:
                            summary["present"] += 1
                            summary["top"] += int(best == taken["row"])
                            summary["accepted_hit"] += int(decision and best == taken["row"])
                        else:
                            summary["absent"] += 1
                            summary["false_positive"] += int(decision)
                    if part != "test":
                        continue
                    before = res["selections"][chosen][i]
                    opt = winner(current[i], indexed.candidates)
                    if opt is not None and current[i][opt] < state["cutoffs"][chosen]:
                        opt = None
                    comparison["seen"] += 1
                    comparison["accept_agreement"] += int((before is None) == (opt is None))
                    if before is None:
                        comparison["refusal_agreement"] += int(opt is None)
                    elif opt is not None:
                        box = cut(im, indexed.candidates[opt].answer)
                        old = res["candidates"][before]
                        comparison["both_returned"] += 1
                        comparison["answer_pixels_exact"] += int(
                            sha256(png(im.crop(box))).hexdigest() == old["sha256"]["answer.png"]
                        )
                        discrepancy = np.max(np.abs(np.array(box) - np.array(old["box"])))
                        comparison["max_edge_difference"] = max(
                            comparison["max_edge_difference"], int(discrepancy)
                        )
                    if true and taken["row"] == 0 and (b, k) not in first:
                        probe(
                            Path(tmp),
                            uid,
                            im,
                            k,
                            questions[i],
                            state["decision"],
                            reader,
                            res,
                            before,
                            rows,
                        )
                        first.add((b, k))
                        rows[-1]["book"] = b
            print(part, len(saved), flush=True)
    assert len(first) == len(FORMS) * len(BOOKS)
    write(
        OUTPUT,
        dict(
            audit=pin,
            program=sha(Path(__file__)),
            load_cpu=warmload,
            median_page_seconds=median(ticks),
            cpu_vs_gpu=comparison,
            annotated_heading_diagnostic=counts,
            calls=rows,
            max_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            resource=receipt(cg, tic),
        ),
    )
    print(sha(OUTPUT), comparison)


if __name__ == "__main__":
    replay(sys.argv[1])
