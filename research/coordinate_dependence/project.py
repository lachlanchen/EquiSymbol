"""Compare Table with its own product projection on the original diagnostic lines."""

from collections import Counter
from pathlib import Path
import os
import sys

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from research.paired_type import audit, learning as fit, study as old
from research.visual_dialogue import common as c
from research.ink_span import study as energy
from . import mass

ROOT = Path("research/coordinate_dependence")
A = c.BASE / "coordinate-dependence"
W = c.HOME / "coordinate-dependence"
PLAN = "179b2d9dbeb7a3ae2de7a1b8e193958e9d8a75f1f26a531df49c6df85b470c90"
EYE = "87ef670375f82f90d4614a44e37aa671ef4261ed1294dd86fc6fed29aa34e3db"


def original():
    verified = old.read("restore", EYE)
    final = verified["training"]["table"]
    observations, releases, material = audit.claims(final)
    assert observations == verified["training"]
    rows = {
        tag: list(old.rows(verified, tag + ".optical.jsonl.gz"))
        for tag in ("table", "pair")
    }
    xfile = old.file(material, fit.m.IMAGES)
    yfile = old.file(material, fit.m.CODES)
    n = fit.m.N + 2 * fit.m.EXTRA
    height, width = material["sizes"]
    x = np.memmap(xfile, "u1", "r", shape=(n, height, width))
    y = np.memmap(yfile, "<u2", "r", shape=(n, fit.m.LENGTH))
    meta = [r for r in old.rows(material, fit.m.LOG) if r["extra"]]
    assert len(meta) == len(rows["table"]) == len(rows["pair"]) == 768
    for j, m in enumerate(meta):
        idx = fit.m.N + j
        for arm in rows:
            z = rows[arm][j]
            assert z["index"] == m["index"] == idx
            assert z["balanced"] == m["shuffled"] and z["unfamiliar"] == (
                m["typeset"] == 4
            )
            assert z["label"] == y[idx].tolist()
    return np.array(x[-768:]), np.array(y[-768:], dtype=np.int64), releases, rows


def total(items):
    out = Counter(n=len(items))
    stats = {}
    for label in ("original", "reduced", "pair"):
        ed = np.array([r["edits"][label] for r in items])
        value = dict(
            edits=int(ed.sum()), exact=int((ed == 0).sum()), cer=float(ed.mean() / 24)
        )
        if label != "pair":
            value["mean_bits"] = float(np.mean([r["bits"][label] for r in items]))
        stats[label] = value
    for r in items:
        out.update(r["counts"])
    assert out["false"] == 0
    assert out["certificate_lines"] >= out["control_lines"]
    return dict(
        totals=dict(out),
        transcripts=stats,
        max_change=float(max(r["max_change"] for r in items)),
        mean_change=float(np.mean([r["mean_change"] for r in items])),
    )


def summary(rows):
    out = {"all": total(rows)}
    for seq in ("passage", "shuffled"):
        for face in ("earlier", "held"):
            selected = [r for r in rows if r["group"] == seq + "-" + face]
            assert len(selected) == 192
            out[seq + "-" + face] = total(selected)
    return out


def row(j, truth, oldpair, oldtable, actual, details, ref, maxima):
    paths = {k: details[k].tolist() for k in ("original", "reduced")} | {
        "pair": oldpair["path"]
    }
    expected = truth.tolist()
    words = {k: fit.old.decode(p) for k, p in paths.items()}
    errors = {k: Levenshtein.distance(w, expected) for k, w in words.items()}
    changed = details["original"] != details["reduced"]
    nn = int(changed.sum())
    nn_old = int((details["original"] != oldtable["path"]).sum())
    nn_production = int((np.asarray(actual) != oldtable["path"]).sum())
    a, b = errors["original"], errors["reduced"]
    counts = dict(
        frames=len(actual),
        changed_frames=nn,
        changed_paths=int(nn > 0),
        changed_transcripts=int(words["original"] != words["reduced"]),
        loss=int(a == 0 < b),
        gain=int(a > 0 == b),
        historical_changes=nn_old,
        historical_production_changes=nn_production,
        false=int(np.sum(changed & details["certificate"])),
        no_change_uncertified=int(np.sum(~changed & ~details["certificate"])),
    )
    for test in ("gate", "control", "certificate"):
        counts[test + "_frames"] = int(details[test].sum())
        counts[test + "_lines"] = int(details[test].all())
    group = ("shuffled" if oldtable["balanced"] else "passage") + (
        "-held" if oldtable["unfamiliar"] else "-earlier"
    )
    return dict(
        ordinal=j,
        group=group,
        truth=expected,
        paths=paths,
        bits=ref,
        counts=counts,
        edits=errors,
        max_change=float(details["budget"].max()),
        mean_change=float(details["budget"].mean()),
        max_discrepancy=maxima,
        frames={
            k: details[k].tolist() for k in ("gate", "control", "certificate", "budget")
        },
    )


@torch.inference_mode()
def projection(x, y, releases, prior):
    sensor = audit.load(releases["table"], "cuda")
    model = sensor.network
    result = []
    for i in range(0, len(x), 96):
        coarse, h = model.read(torch.from_numpy(x[i : i + 96]).cuda())
        _, selection = fit.p.joint_choice(coarse, h, model.refine)
        paths = selection.cpu().tolist()
        for j in range(0, 96, 6):
            index = i + j
            truth = y[index : index + 6]
            features = h[j : j + 6]
            dense = model.refine.dense(features).reshape(
                *features.shape[:-1], fit.g.ROWS, fit.g.COLS
            )
            info, err, one, two = mass.compare(coarse[j : j + 6], dense)
            info = {k: val.cpu().numpy() for k, val in info.items()}
            likelihood = {}
            for key, scores in [("original", one), ("reduced", two)]:
                likelihood[key] = mass.bits(scores, truth)
            for k in range(6):
                pos = index + k
                details = {name: v[k] for name, v in info.items()}
                drift = {key: float(v[1][k]) for key, v in likelihood.items()}
                drift["marginals"] = float(err.max().item())
                ref = {key: float(v[0][k]) for key, v in likelihood.items()}
                result.append(
                    row(
                        pos,
                        truth[k],
                        prior["pair"][pos],
                        prior["table"][pos],
                        paths[j + k],
                        details,
                        ref,
                        drift,
                    )
                )
            del info, one, two, scores, dense
        print("Table and marginal", len(result), flush=True)
    return result


def run(pin):
    t = c.start()
    assert pin == PLAN and not (A / "result.json").exists()
    os.umask(0o077)
    W.mkdir(mode=0o700, exist_ok=True)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
    )
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.94, 0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    x, y, releases, prior = original()
    bindings = c.pins(
        [
            c.check(A / "protocol.md", pin),
            A / "kernel.json",
            "research/formal/CoordinateDependence.lean",
            ROOT / "__init__.py",
            ROOT / "mass.py",
            ROOT / "project.py",
            "tests/test_coordinate_dependence.py",
            c.check(old.path("restore"), EYE),
            *audit.files(old.read("restore", EYE)["training"]["table"]),
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            "research/printed_lines/learning.py",
            old.R / "study.py",
            old.R / "material.py",
        ]
    )
    start = energy.energy()
    rows = projection(x, y, releases, prior)
    board = energy.measure(start)
    assert board["allocated"] < 23 << 30
    assert [r["ordinal"] for r in rows] == list(range(768))
    report = summary(rows)
    maxima = {
        key: max(r["max_discrepancy"][key] for r in rows)
        for key in ("original", "reduced", "marginals")
    }
    file = "inspection.jsonl.gz"
    digest = c.rows(W / file, rows)
    assert list(c.consume(W / file, digest)) == rows
    assert (W / file).stat().st_size < 1 << 30
    c.verify(bindings)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    stats = report["all"]["totals"]
    out = c.save(
        A / "result.json",
        dict(
            stage="result",
            bindings=bindings,
            cost=cost,
            board=board,
            tolerance=mass.CUSHION,
            files={file: digest},
            groups=report,
            verified=True,
            maximum=maxima,
            additional_lines=stats["certificate_lines"] - stats["control_lines"],
        ),
    )
    print("result", out, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
