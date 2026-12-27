"""Compile the labelled training sheets once. No development items here."""

from collections import Counter
from time import perf_counter
import sys
import numpy as np
import torch
from equisymbol.ink_span import camera, eye
from equisymbol.visual_dialogue import ink
from research.whole_passage import study as parent
from . import study as s, alphabet, sheets, weights
from .study import c


def supervision(marks, left, right):
    q = [m for m in marks if m.role == 3]
    p = [m for m in marks if m.role == 1]
    a = [i for i, m in enumerate(p) if left <= m.offset < right]
    if not a or a[-1] - a[0] >= 128:
        return None, "answer"
    if not q or len(q) > 128:
        return None, "question"
    room = 509 - len(q)
    start = max(0, min(len(p) - room, (a[-1] + a[0] + 1 - room) // 2))
    p = p[start : start + room]
    sites = [m.site() for m in q + p]
    if len(set(sites)) != len(sites):
        return None, "collision"
    if any(m.box[2] - m.box[0] > 32 for m in q + p):
        return None, "width"
    record = (len(q), len(p), a[0] - start, a[-1] - start)
    assert 0 <= record[2] <= record[3] < len(p)
    return (q + p, sites, record), None


def training(data, counts):
    raw = c.read(s.TRAIN, data["bindings"][str(s.TRAIN)])["data"]
    for n, lesson in enumerate(
        c.consume(parent.LESSONS, data["files"][parent.LESSONS.name])
    ):
        assert lesson["i"] == n
        i, j, k = lesson["indices"]
        assert c.digest(f"passage-28/{i}/{j}/{k}") == lesson["id"]
        section = raw[i]["paragraphs"][j]
        p = section["context"]
        q = section["qas"][k]
        ans = q["answers"][lesson["alternative"]]
        a = ans["answer_start"]
        b = a + len(ans["text"])
        counts["requests"] += 1
        if a < 0 or p[a:b] != ans["text"]:
            counts["span"] += 1
            continue
        images = []
        failed = None
        for example, style in zip(lesson["examples"], s.STYLES, strict=True):
            page, marks = sheets.form(p, q["question"], style)
            assert example["layout"] == style and example["source"] == ink.visual_hash(
                page
            )
            counts["hashes"] += 1
            compilation, why = supervision(marks, a, b)
            if why:
                failed = why
            images.append((page, marks, compilation))
        if failed:
            counts[failed] += 1
            continue
        counts["admitted"] += 1
        for v, (page, marks, compilation) in enumerate(images):
            yield (n, v), page, marks, compilation


def camera_check(net, dirs, picture, marks, counts):
    row = camera.scan(net, dirs, picture)
    p, q, cuts = camera.separate(net, row)
    a = [m for m in marks if m.role == 1]
    b = [m for m in marks if m.role == 3]
    counts["pages"] += 1
    counts["n_marks"] += len(marks)
    counts["n_detected"] += len(row)
    counts["same_length"] += int(len(row) == len(marks))
    counts["same_roles"] += int(len(p) == len(a) and len(q) == len(b))
    cover = set()
    for box in row.boxes:
        x, y, z, _ = box
        cover.add((y // 32, (x + z) // 8))
    counts["tight_bin_matches"] += sum(m.site() in cover for m in marks)


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "course",
        s.R / "course.py",
        s.R / "sheets.py",
        s.R / "weights.py",
        s.S / "camera.py",
        s.S / "eye.py",
        s.S / "interval.py",
        s.S / "context.py",
        s.file("scan"),
        s.EYE,
        s.R / "alphabet.py",
        s.BIPAR / "data.json",
        s.TRAIN,
        "research/twin_print/draw.py",
        "research/whole_passage/study.py",
        "equisymbol/visual_dialogue/ink.py",
        gpu=True,
    )
    scan = s.load("scan", pin)
    meta = s.load("alphabet", scan["alphabet"])
    data = c.read(s.BIPAR / "data.json", s.COURSE)
    assert data["training"] == 11633 and scan["passed"]
    s.assets()
    b.update(s.fonts())
    s.TEACHING.mkdir(mode=0o700)
    start = s.energy()
    net = weights.optical(scan).cuda()
    net.eye.trunk.to(memory_format=torch.channels_last)
    words = alphabet.vocab()
    known = {words[i]: i for col in alphabet.columns(meta) for i in col}
    # Only the layout branch matters in this training-only geometric diagnostic.
    dirs = net.eye.keys()
    checks = [Counter(), Counter()]
    counts = Counter()
    records = []
    labels = []
    elapsed = perf_counter()

    def write(file):
        pending = []

        def flush():
            if not pending:
                return
            raw = np.concatenate([x[0] for x in pending])
            X = torch.from_numpy(raw).cuda()
            box, query = net.eye(X)
            where = np.concatenate([x[1] for x in pending])
            r, z = torch.from_numpy(where.T.copy()).cuda()
            assert query.shape[1] == 256
            out = query[r, z].float().contiguous().cpu().numpy()
            assert np.isfinite(out).all()
            file.write(out.astype("<f4", copy=False).tobytes())
            pending.clear()

        offset = 0
        for key, page, marks, (chosen, sites, record) in training(data, counts):
            idx, view = key
            if checks[view]["pages"] < 64:
                camera_check(net, dirs, page, marks, checks[view])
            x = camera.line_array(page)
            if pending and sum(len(v[0]) for v in pending) + len(x) > 96:
                flush()
            first = sum(len(v[0]) for v in pending)
            pos = np.asarray(sites, dtype=np.int64) + np.asarray([first, 0])
            pending.append((x, pos))
            records.append([idx, view, offset, *record])
            ids = [known.get(m.ch, 100) for m in chosen]
            labels.append(np.asarray(ids, np.int32))
            counts["unknown_teacher"] += ids.count(100)
            offset += len(ids)
            if len(records) % 1000 == 0:
                print(
                    "training images",
                    len(records),
                    "marks",
                    offset,
                    "sec",
                    round(perf_counter() - elapsed, 1),
                    flush=True,
                )
        flush()
        counts["positions"] = offset

    files = {"queries.bin": c.install(s.TEACHING / "queries.bin", write)}
    assert (
        counts["requests"] == 11633
        and 2 * counts["admitted"] == len(records)
        and counts["admitted"] > 0
    )
    assert (s.TEACHING / "queries.bin").stat().st_size == counts[
        "positions"
    ] * eye.DIM * 4
    arrays = dict(views=np.asarray(records, np.int64), teacher=np.concatenate(labels))
    files["addresses.npz"] = c.install(
        s.TEACHING / "addresses.npz", lambda f: np.savez(f, **arrays)
    )
    with np.load(s.TEACHING / "addresses.npz", allow_pickle=False) as saved:
        assert all(np.array_equal(saved[k], a) for k, a in arrays.items())
    print("admission", counts, "camera", checks, flush=True)
    s.publish(
        "course",
        t,
        b,
        scan=pin,
        files=files,
        device=s.measure(start),
        counts=counts,
        fields=[
            "source",
            "view",
            "offset",
            "question",
            "passage",
            "left",
            "right_inclusive",
        ],
        diagnostics=checks,
        bytes=sum((s.TEACHING / k).stat().st_size for k in files),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
