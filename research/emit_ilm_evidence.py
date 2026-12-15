"""Freeze the model's ink and all source-only rankings before reading WikiQA relevance."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import sys
import cv2
import torch
from research import train_ilm_evidence as fit, emit_stream_horizon as reference
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows
from radial.stream_glance_reader import Reader as Eye
from radial.stream_horizon_reader import Horizon
from radial.stream_horizon import Choice, solve
from radial.ilm.evidence import measure, regions

data = fit.data
ARMS = ("parent", "short", "long")
METHODS = ("mass", "peak", "erased", "lift")
STATIC = ("first", "longest", "overlap")
PATH = data.LOCAL / "held"
FREEZE = data.HOME / "freeze.json"
FILES = ("endpoints.bin", "answers.gz", "pixels.zip")
CODE = sorted(
    set(
        [
            *fit.CODES,
            *reference.CODE,
            "radial/ilm/evidence.py",
            "research/emit_ilm_evidence.py",
            "research/prepare_ilm_evidence.py",
            "research/train_ilm_evidence.py",
        ]
    )
)


def codes():
    return {f: sha(f) for f in CODE}


def load(pin, short, long, device):
    nets = {}
    for k, external in zip(ARMS, (data.PARENT, short, long), strict=True):
        model = fit.restore(pin, external, k)
        nets[k] = Horizon(Eye(model.eval().requires_grad_(False).to(device), fit=external))
    return nets


def questions(pin):
    for r, q, page in data.inputs(pin):
        yield dict(section="wiki", **{k: v for k, v in r.items() if k not in ("q", "p")}), q, page
    pagebook = reference.pages
    info = pagebook.enrolled(reference.XQUAD)
    for lang in pagebook.LANGS:
        for j, q, p, _ in pagebook.reopen(pagebook.PRIVATE / lang, info["sides"][lang]):
            yield dict(section=lang, index=j, status="ok"), q, p


def record_bounds(q, p, bounds, z, seen):
    boxes = regions(bounds, len(p))
    a = Counter(q.cells)
    overlap = []
    answers = []
    for b in boxes:
        # The ordering of this baseline only uses multiplicities of physical pictures.
        counts = Counter(p.cells[b.start : b.stop])
        overlap.append(sum((a & counts).values()))
        out = reference.pixels(p, Choice(b, 0.0), z, seen)
        del out["log_probability"]
        answers.append(out)
    return dict(
        regions=answers,
        overlap=overlap,
        ranks=dict(
            first=list(range(len(boxes))),
            longest=sorted(range(len(boxes)), key=lambda j: -boxes[j].length),
            overlap=sorted(range(len(boxes)), key=lambda j: -overlap[j]),
        ),
    )


def rank(net, q, p, bounds, fs, z, seen):
    tape = {}
    results = {}
    for method in ("question", "erased"):
        features = net.measure(q, p, erased=method == "erased")
        scores = measure(features, net.head, bounds)
        results[method] = scores
        tape[method] = dict(
            features=reference.put(fs, features),
            log_mass=scores.log_mass,
            log_peak=scores.log_peak,
            outside=scores.outside,
            free=reference.pixels(p, scores.best, z, seen),
            containing=scores.containing,
        )
    y = results["question"]
    blank = results["erased"]
    return dict(
        tape=tape,
        ranks=dict(
            mass=y.ranking(),
            peak=y.ranking("peak"),
            erased=blank.ranking(),
            lift=y.ranking("lift", baseline=blank),
        ),
    )


@torch.inference_mode()
def run(nets, pin, folder, start):
    rows = []
    seen = set()
    metrics = Counter()
    with (folder / FILES[0]).open("xb") as fs, ZipFile(
        folder / FILES[2], "x", compression=ZIP_DEFLATED
    ) as z:
        for record, q, p in questions(pin):
            section = record["section"]
            metrics[section] += 1
            rows.append(record)
            if record["status"] != "ok":
                assert section == "wiki" and q is None and p is None
                metrics["missing"] += 1
                continue
            assert p == p.strip_labels() and q == q.strip_labels()
            record.update(question=q.fingerprint, page=p.fingerprint, sizes=[len(q), len(p)], arms={})
            if section == "wiki":
                record.update(record_bounds(q, p, record["bounds"], z, seen))
                metrics["regions"] += len(record["bounds"])
            for k, net in nets.items():
                if section == "wiki":
                    result = rank(net, q, p, record["bounds"], fs, z, seen)
                    metrics["ordered_pairs"] += len(p) * (len(p) + 1)
                    metrics["region_returns"] += len(METHODS)
                    repeat = 2
                else:
                    features = net.measure(q, p)
                    winner = solve(features, net.head).winner
                    result = dict(
                        features=reference.put(fs, features), free=reference.pixels(p, winner, z, seen)
                    )
                    repeat = 1
                record["arms"][k] = result
                metrics["free"] += repeat
                metrics["sites"] += len(p) * repeat
            if not len(rows) % 128:
                print("sentences", len(rows), round(perf_counter() - start, 2), flush=True)
                fit.guard(start)
        assert fs.tell() == metrics["sites"] * 66 * 4
    assert (metrics["wiki"], metrics["en"], metrics["zh"], metrics["missing"]) == (296, 1190, 1190, 5)
    assert metrics["free"] == 3 * (291 * 2 + 2380)
    save_rows(folder / FILES[1], rows)
    metrics["pictures"] = len(seen)
    return metrics


def sealed(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Supply external output SHA")
    meta = read(FREEZE)
    assert meta["code"] == codes() and meta["xquad"] == reference.XQUAD
    data.require(meta["source"])
    assert meta["parent"] == data.PARENT == sha(data.MATERIAL)
    for arm in fit.ARMS:
        assert sha(data.HOME / f"{arm}.json") == meta[arm]
    assert meta["files"] == {f: sha(PATH / f) for f in FILES}
    return meta


def main(pin, short, long):
    cv2.setNumThreads(1)
    start = perf_counter()
    if not __debug__ or FREEZE.exists() or PATH.exists():
        raise ValueError("Preserve earlier replies")
    with fit.base.job(0.64) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        before = fit.base.energy(owner.gpus)
        code = codes()
        nets = load(pin, short, long, owner.device)
        with TemporaryDirectory(dir=data.LOCAL) as tmp:
            path = Path(tmp)
            totals = run(nets, pin, path, start)
            files = {f: sha(path / f) for f in FILES}
            assert code == codes()
            path.rename(PATH)
        write(
            FREEZE,
            dict(
                source=pin,
                xquad=reference.XQUAD,
                parent=data.PARENT,
                short=short,
                long=long,
                code=code,
                totals=totals,
                heads={k: v.head.tolist() for k, v in nets.items()},
                files=files,
                begin_energy=before,
                last_energy=fit.base.energy(owner.gpus),
                cost=fit.guard(start),
            ),
        )
        print(sha(FREEZE), totals)


if __name__ == "__main__":
    main(*sys.argv[1:])
