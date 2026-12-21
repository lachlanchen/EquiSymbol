"""Compare terminal Conserve proposals before looking at any new decisions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from time import perf_counter
import sys
import runpy
import json
import torch

from equisymbol import unbound_ink as u
from research.interval_fibres import emit as old, study as s
from research.visual_calibration import fit as f
from research.visual_calibration.fit import c, train, emit
from research.stream_runtime import job
from research.stream_exam_kit import load_rows, save_rows
from research.train_stream_corpus import energy

ROOT = Path("evidence/stream-v1/unbound-ink")
HERE = Path("research/unbound_ink")
HOME = Path.home() / ".cache/equisymbol/unbound-ink"
LEDGER = HOME / "calibration.gz"
MODEL = Path("equisymbol/unbound_ink.py")
TEST = Path("tests/test_unbound_ink.py")
PUBLIC = ROOT / "scale.json"
PLAN = "f95916330b6dc0f56e245ccb7949805f526bfe11ea6fe4090a59827812f1e74b"
PROOF = "64dd5db2147e654fe2ed4aec4cb6cda169a42cfbca2c3c9e7d08df5d9a44b3f2"
PROFILE = "d729f76e2e95bad3eaee0b0d30fc7d86e6310aa47f13726b029d86903d7a5ca0"


def binding(pin):
    prior, files = s.read("recount", pin)
    assert prior["checked"]
    args = files[str(s.path("fit"))], files[str(s.path("emit"))]
    fit, _ = s.read("fit", args[0])
    assert fit["complete"] and fit["repeatable"] and not fit["reset"]
    res, _ = s.read("emit", args[1])
    assert res["complete"] and set(res["files"]) == set(old.ASSETS)
    for file, digest in res["files"].items():
        c.PIN(old.FOLDER / file, digest)
    c.PIN(ROOT / "protocol.md", PLAN)
    c.PIN(ROOT / "proof.json", PROOF)
    f.release(PROFILE)
    return dict(
        plan=PLAN,
        proof=PROOF,
        profile=PROFILE,
        source=f.PRIOR,
        previous=pin,
        fit=args[0],
        outputs=args[1],
        calls=res["files"]["calls.gz"],
        old=emit.bindings(f.PRIOR, f.SCALE),
        code=c.ENGINE(
            TEST,
            HERE / "__init__.py",
            HERE / "scale.py",
            MODEL,
            "equisymbol/visual_quotation.py",
            "equisymbol/visual_calibration.py",
            "research/visual_support/read.py",
            "research/visual_calibration/fit.py",
            "research/quote_or_silence/train.py",
            "research/quote_or_silence/source.py",
        ),
    )


def open_eye(bound, device, capture, limits=None):
    bank, *inputs = old.sources()
    fit, _ = s.read("fit", bound["fit"])
    raw = old.engine("conserve", fit, bank, device, capture=False)
    profile = f.v.Filter.load(f.FIT, bound["profile"])
    return u.Reader(raw, profile, limits, capture=capture), inputs


def verify(eye, inputs, expected):
    docs, photos, _ = inputs
    archive = old.FOLDER / "calls.gz"
    records = (r for r in load_rows(archive, expected) if r["camera"] == "conserve")
    tasks = old.old.work(docs, photos, "conserve")
    m = eye.net
    counts = Counter()
    seen = {}
    with TemporaryDirectory(dir=HOME) as td, ZipFile(old.PAGES) as images, ZipFile(
        Path(td) / "first.zip", "x"
    ) as p, ZipFile(Path(td) / "second.zip", "x") as q:
        z = images, p, q, set(), set()
        for meta, base in zip(tasks, records, strict=True):
            assert all(base[k] == v for k, v in meta.items())
            row = old.old.one("runs", m, meta, docs, z, seen, m.device)
            # JSON round trip handles e.g. the coordinates of the original patches.
            if json.loads(json.dumps(row["reply"])) != base["reply"]:
                raise ArithmeticError(
                    "Changed proposal at record " + str(counts["calls"])
                )
            counts["calls"] += 1
            if key := row["reply"]["error"]:
                counts[key] += 1
            else:
                x = m.attention.take()
                assert (
                    x["any"] + 1.0e-4 >= x["peak"]
                    and x["copies"] + 1.0e-4 >= x["transport"]
                )
                counts["same"] += 1
    assert counts["calls"] == 8 * 357 and sum(counts.values()) == 2 * counts["calls"]
    return dict(counts)


def training(eye):
    f.source()
    data = c.base.dataset(c.COURSE)
    select = data["calibration"]
    assert sorted(set(select)) == select.tolist() and len(select) == 658
    batch = train.Course("calibration", data, eye.net.attention.lexicon, eye.net.device)
    assigned = []
    enc = f.Pictures()
    picked = set(select)
    for ordinal, row in enumerate(c.project.rows("calibration", c.read(c.sources.OUT))):
        if ordinal in picked:
            code = c.sources.LANG.index(row["language"])
            assert int(batch.rows[len(assigned), 0]) == code
            assigned.append(f.v.group(eye.rule.density, enc.ids(row["question"])))
    assert len(assigned) == batch.n == 658
    return batch, assigned


def collect(reader, batch, assigned):
    records = [None] * batch.n
    for k in range(len(batch.plan)):
        ids, field = batch.batch(k)
        pos, matrix = u.measure(reader, field)
        limit = field.sizes.sum(1)
        left = pos // u.cuts.W
        assert (left >= field.sizes[:, 0]).all() and (
            left + pos % u.cuts.W < limit
        ).all()
        relative = pos - field.sizes[:, 0] * u.cuts.W
        labels = batch.gold[ids]
        for i, j, t, x in zip(
            ids.tolist(),
            relative.tolist(),
            labels.tolist(),
            matrix.tolist(),
            strict=True,
        ):
            assert records[i] is None
            records[i] = dict(
                order=i,
                group=assigned[i],
                position=j,
                target=t,
                scores=dict(zip(u.COMPONENTS, x, strict=True)),
            )
    return records


def levels(rows):
    assert [x["order"] for x in rows] == list(range(658))
    scores = [r["scores"] for r in rows]
    hits = [r["position"] == r["target"] for r in rows]
    groups = [r["group"] for r in rows]
    return u.calibrate(scores, hits, groups)


def release(pin):
    h = c.admit(PUBLIC, pin)
    b = h["bindings"]
    assert b == binding(b["previous"]) and h["replay"]["calls"] == 8 * 357
    raw = list(load_rows(LEDGER, h["observations"]))
    assert levels(raw) == (h["limits"], h["ranks"])
    return h


@torch.inference_mode()
def main(protocol, proof, pin):
    u.strict.prepare()
    t = perf_counter()
    cg = c.bounds(20, True)
    if (
        not __debug__
        or protocol != PLAN
        or proof != PROOF
        or PUBLIC.exists()
        or LEDGER.exists()
    ):
        raise ValueError("One signed replay required")
    HOME.mkdir(exist_ok=True, parents=True, mode=0o700)
    if HOME.stat().st_mode & 0o077:
        raise PermissionError(HOME)
    b = binding(pin)
    old.old.base.numerical()
    check = runpy.run_path(str(TEST))["fixture"]
    with job(0.94) as w:
        initial = energy(w.gpus)
        cpu, gpu = check(), check(w.device)
        torch.testing.assert_close(cpu, gpu, rtol=1e-6, atol=2e-6)
        eye, inputs = open_eye(b, w.device, True)
        start = perf_counter()
        checked = verify(eye, inputs, b["calls"])
        replay = perf_counter() - start
        print("replay", checked, round(replay, 2), flush=True)
        batch, group = training(eye)
        records = collect(eye.net.reader, batch, group)
        limits, ranks = levels(records)
        cost = train.usage(cg, t, w, initial)
        params = eye.net.inventory()
    assert binding(pin) == b
    c.write(
        PUBLIC,
        dict(
            bindings=b,
            replay=checked,
            replay_s=replay,
            fixture_max=float((cpu - gpu).abs().max()),
            cost=cost,
            inventory=params,
            observations=save_rows(LEDGER, records),
            limits=limits,
            ranks=ranks,
        ),
    )
    stamp = f.sha(PUBLIC)
    release(stamp)
    print(stamp, limits, ranks["transport"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
