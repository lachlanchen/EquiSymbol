"""Both language selectors on exactly the archived real cuts, ordered without character references."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import numpy as np
import torch
from radial.stream_cut_pointer import adapt
from radial import stream_cut_reader as cuts
from radial.stream_exchange import dumps
from radial.stream_quote_page import Page, restore
from research import emit_stream_image_pointer as earlier, prepare_stream_cut_pointer as pages
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_excerpts import bound

data = pages.data
OUT = pages.OUT / "freeze.json"
LOCAL = pages.LOCAL / "responses"
SCRIPT = "research/emit_stream_cut_pointer.py"
ARMS = ("native", "partner")
MODES = ("field", "cuts", "anchors")
TREATMENTS = tuple(a + "-" + m for a in ARMS for m in MODES)
PRIOR = earlier.OUT / "verification.json"
TABLES = {k + "." + suffix for k in TREATMENTS for suffix in ("logits", "u8")}
FILES = TABLES | {"answers.jsonl.gz", "pictures.zip"}


def binding(pin, proof, adaptation):
    if not pin or sha(pages.DOC) != pin or sha(PRIOR) != proof or adaptation != cuts.SELECTION:
        raise ValueError("Require both prior checks and a fixed page map")
    archive = read(earlier.CLOSURE)
    assert read(PRIOR)["freeze"] == sha(earlier.CLOSURE)
    assert earlier.releases(archive["bindings"]["proof"])[0] == archive["bindings"]
    assert sha(cuts.BASE / cuts.PUBLIC / "crops" / "verification.json") == adaptation
    return dict(
        pages=pin,
        attention=proof,
        cuts=adaptation,
        models={a: archive["bindings"]["models"][a] for a in ARMS},
        reader=cuts.PIN,
        weights=cuts.ASSETS,
        code={
            p: sha(p)
            for p in [
                SCRIPT,
                pages.SCRIPT,
                "radial/stream_cut_pointer.py",
                "radial/stream_cut_reader.py",
                "radial/stream_passage_pointer.py",
                "radial/stream_pointer_vision.py",
                "radial/stream_quote_page.py",
                "research/emit_stream_image_pointer.py",
            ]
        },
    )


def roster(pin):
    sources, questions = pages.requests(pin)
    records = []
    for j, src in enumerate(sources):
        for slot in range(2):
            records.append(
                dict(
                    index=len(records),
                    photo=j,
                    id=src["id"],
                    edition=src["edition"],
                    slot=slot,
                    ordered=src["ordered"],
                    length=src["retained"],
                    words={},
                    arms={},
                    scores={},
                    views={},
                    addresses={},
                )
            )
    assert len(records) == 688
    return sources, questions, records


def fields(group, archive, sources, questions, joint):
    loaded = {}
    for record in group:
        j = record["photo"]
        if j not in loaded:
            loaded[j] = pages.ordered(joint, archive, sources[j])
        p = loaded[j]
        q = Page.prepare(
            joint.alphabet.spelling.render(questions[record["id"]]["questions"][record["slot"]].encode())
        )
        assert p.cells.fingerprint == sources[j]["fingerprint"]
        yield q, p


def saved(store, key, body):
    name = data.digest(body)
    if name not in key:
        store.writestr(ZipInfo(name + ".eqg"), body)
        key.add(name)
    return name


def capture(reader, arm, mode, group, examples, files, pictures, written):
    observations = []
    key = arm + "-" + mode
    pairs = []
    for row, (q, p) in zip(group, examples, strict=True):
        pairs.append((q.cells, p.cells))
        nq = len(q.cells)
        assert row.setdefault("query", nq) == nq
        wire = saved(pictures, written, dumps(reader.joint.encode(q.cells)))
        assert row.setdefault("question", wire) == wire
        if saved(pictures, written, dumps(reader.joint.encode(p.cells))) != row["ordered"]:
            raise ArithmeticError("Original ink changed")

    def note(features, z, omit):
        assert not omit and not observations
        observations.append(features)
        matrix = z.float().cpu().numpy()
        for i, r in enumerate(group):
            q, n = r["query"], r["length"]
            text = list(features.reading[i])
            assert r["words"].setdefault(mode, text) == text and tuple(map(len, text)) == (q, n)
            image = features.page.attention[i, : q + n].cpu().numpy().tobytes()
            line = matrix[i, q * 96 : (q + n) * 96].astype("<f4", copy=False)
            assert len(line) == n * 96 and int(np.isfinite(line).sum()) == sum(
                min(96, s + 1) for s in range(n)
            )
            raw = line.tobytes()
            files[key + ".logits"].write(raw)
            files[key + ".u8"].write(image)
            r["scores"][key] = data.digest(raw)
            r["views"][key] = dict(
                heads=data.digest(image), windows=int(features.windows[i]), missing=i in features.missing
            )

    result = reader.predict(pairs, verify=True, observe=note)
    counts = Counter()
    (state,) = observations
    for j, (row, (q, p), reply) in enumerate(zip(group, examples, result[arm], strict=True)):
        if reply is not None:
            doc = restore(reader.joint, q, p, reply, state.reading[j], state.windows[j])
            row["addresses"][key] = list(doc.positions)
        else:
            assert j in state.missing
            row["addresses"][key] = []
        earlier.persist(arm, reply, row, pictures, written, counts)
        row["arms"][key] = row["arms"].pop(arm)
    return counts


@torch.inference_mode()
def panel(arm, pin, dev, records, sources, questions, files, pictures, seen, archive):
    t = perf_counter()
    bench = earlier.Reader.load(arm, pin, device=dev)
    eye = cuts.restore(device=dev)
    assert all(
        torch.equal(v, eye.camera.state_dict()[k]) for k, v in bench.eye.camera.state_dict().items()
    )
    models = dict(field=bench, cuts=adapt(bench, eye), anchors=adapt(bench, eye, anchors=True))
    torch.cuda.synchronize()
    load = perf_counter() - t
    summary = {k: Counter() for k in MODES}
    times = Counter()
    for i in range(0, len(records), earlier.BATCH):
        group = records[i : i + earlier.BATCH]
        examples = list(fields(group, archive, sources, questions, bench.joint))
        for mode, reader in models.items():
            start = perf_counter()
            score = capture(reader, arm, mode, group, examples, files, pictures, seen)
            torch.cuda.synchronize()
            times[mode] += perf_counter() - start
            summary[mode].update(score)
        if i % (earlier.BATCH * 16) == 0:
            print(arm, i + len(group), dict(times), round(perf_counter() - t, 2), flush=True)
    return dict(counts=summary, times=times, load=load, elapsed=perf_counter() - t)


def authenticated(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Authenticate the complete six-way release first")
    info = read(OUT)
    h = info["bindings"]
    assert h == binding(h["pages"], h["attention"], h["cuts"])
    hashes = info["files"]
    assert set(hashes) == FILES and all(sha(LOCAL / p) == s for p, s in hashes.items())
    plans, questions, records = roster(h["pages"])
    outputs = list(load_rows(LOCAL / "answers.jsonl.gz", hashes["answers.jsonl.gz"]))
    for row, expected in zip(outputs, records, strict=True):
        assert all(row[k] == v for k, v in expected.items() if not isinstance(v, dict))
        assert all(set(row[k]) == set(TREATMENTS) for k in ("views", "arms", "scores", "addresses"))
        assert set(row["words"]) == set(MODES)
    return plans, questions, outputs


def main(pin, proof, adaptation):
    t = perf_counter()
    if not __debug__ or OUT.exists() or LOCAL.exists():
        raise ValueError("Keep the first response on each page")
    torch.set_num_threads(1)
    fixed = binding(pin, proof, adaptation)
    sources, questions, rows = roster(pin)
    earlier.lens.numerical()
    with earlier.lens.job(0.76) as worker, TemporaryDirectory(dir=pages.LOCAL) as tmp:
        path = Path(tmp)
        timings = {}
        written = set()
        start = earlier.lens.energy(worker.gpus)
        with ZipFile(pages.base.ROOT / "ink.zip") as archive, ZipFile(
            path / "pictures.zip", "x"
        ) as pictures, ExitStack() as stack:
            files = {k: stack.enter_context((path / k).open("xb")) for k in TABLES}
            for arm in ARMS:
                timings[arm] = panel(
                    arm,
                    fixed["models"][arm],
                    worker.device,
                    rows,
                    sources,
                    questions,
                    files,
                    pictures,
                    written,
                    archive,
                )
                gc.collect()
                torch.cuda.empty_cache()
        stop = earlier.lens.energy(worker.gpus)
        assert fixed == binding(pin, proof, adaptation)
        assert all(tuple(r["arms"]) == TREATMENTS for r in rows)
        save_rows(path / "answers.jsonl.gz", rows)
        assets = {p.name: sha(p) for p in sorted(path.iterdir())}
        assert set(assets) == FILES
        obj = dict(
            bindings=fixed,
            files=assets,
            distinct=len(written),
            models=timings,
            requests=len(rows),
            decisions=len(rows) * 6,
            energy_before=start,
            energy_after=stop,
            cost=bound(t),
        )
        path.rename(LOCAL)
    write(OUT, obj)
    print("terminal", sha(OUT), obj["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
