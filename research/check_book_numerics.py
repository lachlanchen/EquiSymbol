"""Replay image-only browser selections against the signed long-page comparison."""

from base64 import b64decode
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from radial import build_book as build
from radial import pack_book, stream_scroll as g
from radial.stream_folio import Folio
from radial.stream_ink_sheet import sheet, unpack
from research import emit_stream_scroll as run
from research import grade_stream_scroll as grade
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha

PLAN = "350e83669c092a309c16eaab8a77d84f0f3fab5cd7e17b7067f1f9a8b080df7c"
PUB = run.PUBLIC / "book"
SHELL = Path("docs/book.html")
DRIVER = Path("research/book_node.mjs")
RESULT = PUB / "numerical.json"
ROWS = PUB / "rows.jsonl.gz"


@contextmanager
def worker():
    raw = build.original(Path("docs/reader.html"), build.READER)
    source = pack_book.unique(raw.decode(), '<script type="application/json" id="pack">')
    assets = json.loads(source)
    program = (build.HOME / "core.js").read_text()
    for name in ["frame.js", "book_score.js", "book_sheet.js"]:
        program += "\n" + (build.HOME / name).read_text()
    program += "\nconst BookCarrierHead=" + json.dumps(build._HEAD.decode()) + ";\n"
    path = build.HOME
    if pack_book.PIN:
        site = build.original(SHELL, pack_book.PIN).decode()
        for name in ("core.js", "frame.js", "book_score.js", "book_sheet.js"):
            assert (path / name).read_text() in site
    with TemporaryDirectory() as temp:
        d = Path(temp)
        runner = d / "scroll.mjs"
        weights = d / "weights.json"
        weights.write_text(source)
        runner.write_text(program + DRIVER.read_text())
        cmd = ["node", "--max-old-space-size=512", str(runner), str(weights)]
        # One model process for the whole panel. Image I/O is anonymous.
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

        def block():
            size = p.stdout.read(4)
            if len(size) != 4:
                raise EOFError("short header")
            n = struct.unpack("<I", size)[0]
            if not 0 < n <= 16_000_000:
                raise ValueError(n)
            value = p.stdout.read(n)
            if len(value) != n:
                raise EOFError("short data")
            return value

        try:
            params = block().hex()
            assert len(params) == 64 and assets["format"] == "f32"

            def call(q, page):
                first = sheet(q)
                second = sheet(Folio(page))
                p.stdin.write(struct.pack("<II", len(first), len(second)))
                p.stdin.write(first)
                p.stdin.write(second)
                p.stdin.flush()
                desc = json.loads(block())
                raw = block()
                positions = np.frombuffer(block(), "<f8")
                ink = unpack(block())
                bands = [np.frombuffer(block(), "<f4").reshape(-1, g.WIDTH) for _ in desc["views"]]
                return desc, raw, positions, ink, bands

            yield call, params
            p.stdin.close()
            assert p.wait(timeout=15) == 0 and not p.stdout.read(1)
        finally:
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdin.close()
            p.stdout.close()


def combined(q, n, bands):
    # Independent dense scatter. This materializes all alternatives and
    # computes a mean logit over the views that actually contain each one.
    grids = g.windows(q, n)
    val = np.zeros((n, g.WIDTH), dtype=np.float64)
    count = np.zeros_like(val, dtype=np.int32)
    offsets = [0.0]
    residual = 0.0
    for i, ((a, b), z) in enumerate(zip(grids, bands, strict=True)):
        valid = g.check(z, b - a)
        if i:
            prev, end = grids[i - 1]
            old = bands[i - 1][a - prev :].astype(np.float64)
            overlap = g.mask(end - a)
            delta = z[: end - a][overlap] - old[overlap]
            offsets.append(offsets[-1] + float(delta.mean()))
            residual += float(((delta - delta.mean()) ** 2).sum())
        val[a:b][valid] += z[valid].astype(np.float64) - offsets[-1]
        count[a:b][valid] += 1
    valid = g.mask(n)
    assert np.array_equal(valid, count > 0)
    val[~valid] = -np.inf
    val[valid] /= count[valid]
    key = int(np.argmax(val))
    left, w = divmod(key, g.WIDTH)
    mode = val[left, w]
    raw = np.exp(val - mode)
    masses = raw / raw.sum()
    return g.Address(left, w + 1), float(mode), masses.sum(1), float(masses[left, w]), residual


def verify(q, page, output):
    d, raw, positions, ink, bands = output
    n = len(page)
    geom = g.windows(len(q), n)
    assert [(v["start"], v["end"]) for v in d["views"]] == list(geom)
    assert positions.shape == (n,) and np.isfinite(positions).all() and d["intervals"] == g.legal(n)
    decoded, errs = g.Address.receive(raw)
    pred, diag = g.combine(len(q), n, bands, arms=("aligned",))
    aligned = pred["aligned"]
    dense, value, probs, mass, _ = combined(len(q), n, bands)
    assert decoded == aligned.address == dense and raw == dense.pack() and not any(errs)
    assert decoded.cells(page) == ink and diag.candidates == g.legal(n)
    assert dense.left == d["start"] and dense.length == d["length"]
    score_error = max(abs(value - d["score"]), abs(aligned.score - d["score"]))
    mass_error = max(float(np.max(np.abs(probs - positions))), abs(d["probability"] - mass))
    assert mass_error < 1e-9 and score_error < 1e-9
    return dict(
        left=decoded.left,
        right=decoded.right,
        candidates=d["intervals"],
        windows=len(geom),
        score_error=score_error,
        mass_error=mass_error,
        browser_ms=d["ms"],
        packet_sha256=sha256(raw).hexdigest(),
        image=ink.fingerprint,
    )


def compare(q, cells, call, ref, f, images):
    resp = call(q, cells)
    observed = verify(q, cells, resp)
    ans = ref["arms"]["aligned"]
    max_err = 0.0
    tested = 0
    old = []
    for z, v in zip(resp[-1], (t for t in ref["logits"] if t["view"] == "window"), strict=True):
        n = v["n"]
        f.seek(v["offset"])
        buf = f.read(v["bytes"])
        assert sha256(buf).hexdigest() == v["sha"]
        orig = np.frombuffer(buf, "<f4").reshape(n, g.WIDTH)
        m = g.check(orig, n)
        old.append(orig)
        tested += int(m.sum())
        max_err = max(max_err, float(np.max(np.abs(z[m].astype(float) - orig[m]))))
    before, value, _, _, _ = combined(len(q), len(cells), old)
    ink = before.cells(cells)
    rgba = run.first.serialize(ink)
    assert (
        ans["picture"] == ink.fingerprint
        and sha256(rgba).hexdigest() == ans["rgba"]
        and images.read(ans["rgba"]) == rgba
    )
    assert (ans["left"], ans["right"]) == (before.left, before.right)
    assert before.pack() == b64decode(ans["packet"]) and abs(value - ans["score"]) < 1e-8
    return dict(
        **observed,
        archived_start=before.left,
        archived_end=before.right,
        compared_logits=tested,
        max_logit_delta=max_err,
        packet_identical=before.pack() == resp[1],
        rgba_identical=ink == resp[3],
        start_identical=observed["left"] == before.left,
        width_identical=before.length == len(resp[3]),
    )


def chosen(lang, info):
    home = run.data.PRIVATE / lang
    ids = {}
    for r in load_rows(home / "questions.gz", info["files"]["questions.gz"]):
        if r["doc"] in ids:
            continue
        ids[r["doc"]] = r["index"]
        if len(ids) == 16:
            break
    return {index: doc for doc, index in ids.items()}


def stats(rows):
    covered = [r for r in rows if r["eligible"]]
    return dict(
        requested=len(rows),
        eligible=len(covered),
        length_excluded=len(rows) - len(covered),
        long=sum(r["windows"] > 1 for r in covered),
        scores=sum(r["compared_logits"] for r in covered),
        location_choices=sum(r["candidates"] for r in covered),
        max_wasm_torch_delta=max((r["max_logit_delta"] for r in covered), default=None),
        max_normalized_delta=max((r["mass_error"] for r in covered), default=None),
        max_reduction_delta=max((r["score_error"] for r in covered), default=None),
        **{
            name: sum(r[name] for r in covered)
            for name in ["start_identical", "width_identical", "packet_identical", "rgba_identical"]
        },
    )


def main(release, assessment, tablet):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and not RESULT.exists() and not ROWS.exists()
    assert sha(PUB / "design.md") == PLAN
    assert pack_book.PIN and sha(SHELL) == pack_book.PIN and sha(PUB / "browser.json") == tablet
    assert read(PUB / "browser.json")["online_sha256"] == pack_book.PIN
    assert sha(grade.RESULT) == assessment and read(grade.RESULT)["release"] == release
    freeze, records = run.frozen(release)
    fit = freeze["bindings"]["fit"]
    assert (
        json.loads(
            pack_book.unique(
                (Path("docs/reader.html")).read_text(), '<script type="application/json" id="pack">'
            )
        )["fit"]
        == fit
    )
    inputs = run.data.enrolled(run.SOURCE)
    chosen_ids = {k: chosen(k, v) for k, v in inputs["sides"].items()}
    outputs = []
    with worker() as (call, params), (run.DEST / "logits.bin").open("rb") as logits, ZipFile(
        run.DEST / "answers.zip"
    ) as pictures:
        for r, (spec, question, cells) in zip(records, run.sources(inputs), strict=True):
            assert all(r[k] == v for k, v in spec.items())
            lang = spec["lang"]
            index = spec["index"]
            if index not in chosen_ids[lang] or spec["condition"] != "intact":
                continue
            q, n = spec["sizes"]
            ok = 0 < n <= 8192 and 0 < q <= 959 and (n + q <= 960 or q <= 576)
            row = dict(**spec, article=chosen_ids[lang][index], eligible=ok)
            if ok:
                row.update(compare(question, cells, call, r, logits, pictures))
            outputs.append(row)
    assert len(outputs) == sum(map(len, chosen_ids.values())) * len(run.VIEWS)
    assert len({(r["lang"], r["article"], r["view"]) for r in outputs}) == len(outputs)
    reports = {
        lang + "_" + view: stats([r for r in outputs if r["lang"] == lang and r["view"] == view])
        for lang in run.data.LANGS
        for view in run.VIEWS
    }
    ledger = save_rows(ROWS, outputs)
    write(
        RESULT,
        dict(
            design=PLAN,
            book=pack_book.PIN,
            browser=tablet,
            reader=build.READER,
            freeze=release,
            grade=assessment,
            inputs=run.SOURCE,
            node=subprocess.check_output(["node", "--version"], text=True).strip(),
            code={
                str(path): sha(path)
                for path in [
                    Path(__file__),
                    DRIVER,
                    Path("radial/stream_scroll.py"),
                    Path("radial/build_book.py"),
                    Path("radial/pack_book.py"),
                    build.HOME / "book_score.js",
                    build.HOME / "core.js",
                    build.HOME / "book_sheet.js",
                    build.HOME / "frame.js",
                ]
            },
            physical_fit=fit,
            parameters_sha256=params,
            details=ledger,
            combined=stats(outputs),
            reports=reports,
            resource=receipt(cg, start),
        ),
    )
    print(sha(RESULT), stats(outputs))


if __name__ == "__main__":
    main(*sys.argv[1:])
