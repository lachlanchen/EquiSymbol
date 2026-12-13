"""Read both editions and the singleton deck before estimating any transfer errors."""

from __future__ import annotations
import sys
from base64 import b64encode
from collections import Counter
from copy import copy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import numpy as np
import cv2
import torch
from safetensors.torch import load_file

from radial import read_lines, stream_crop_observation as crop
from radial.stream_exchange import dumps
from research import read_stream_flow as flow
from research import train_stream_crop_learning as fit
from research import choose_stream_reading_layer as earlier
from research import paint_stream_reading_layer as deck
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, write, read

HERE = "research/emit_stream_crop_readings.py"
m = fit.m
test = fit.source.test
OUT = m.PUBLIC / "freeze.json"
ROOT = m.STORE / "readings"
READERS = ("field", *fit.ARMS)
METHODS = ("line", *READERS)
HISTORY = "ac66299cf38a8fe6da28b1fda676238f70c3c24711225239099d62f90ca601bf"
FILES = (
    "single.npz",
    "sources.zip",
    "pixels.zip",
    "pages.jsonl.gz",
    "requests.jsonl.gz",
    "replies.jsonl.gz",
)


def sign(features, cuts, tone, old):
    if old != HISTORY:
        raise ValueError("Use the original comparison")
    prep = fit.source.validate(features)[0]
    fits = {
        a: fit.check(a, pin, features)["weights"] for a, pin in zip(fit.ARMS, (cuts, tone), strict=True)
    }
    earlier.authenticate(m.PARENT)
    previous, asked, logs = flow.verify(old)
    extra = test.verify(prep["pages"])
    assert previous["reader"] == m.PARENT and read_lines.PIN == previous["weights"]
    scripts = [
        HERE,
        fit.HERE,
        earlier.HERE,
        deck.HERE,
        flow.HERE,
        flow.old.HERE,
        "radial/read_lines.py",
        "radial/stream_page_reading.py",
        "radial/stream_optical_words.py",
        "radial/stream_crop_observation.py",
        "radial/stream_flow.py",
        "radial/stream_capture.py",
    ]
    sig = dict(
        features=features,
        cuts=cuts,
        tone=tone,
        weights=fits,
        old=old,
        parent=m.PARENT,
        pages=prep["pages"],
        language=flow.old.PIN,
        boundaries=read_lines.PIN,
        camera=read_lines.materials("print"),
        bindings={s: sha(s) for s in scripts},
    )
    return sig, asked, logs, extra


def verify(stamp):
    if not stamp or sha(OUT) != stamp:
        raise ValueError("Bind the complete reading release")
    rec = read(OUT)
    sg, asked, logs, extra = sign(*(rec[k] for k in ("features", "cuts", "tone", "old")))
    assert all(rec[k] == v for k, v in sg.items())
    assert set(rec["files"]) == set(FILES)
    assert rec["files"] == {p.name: sha(p) for p in ROOT.iterdir()}
    outputs = {k: flow.load(ROOT, rec["files"], k) for k in ("pages", "requests", "replies")}
    assert [len(outputs[k]) for k in outputs] == [
        len(asked) + len(logs["sources"]) + 2 * len(extra),
        1376,
        rec["physical"],
    ]
    assert len(set(r["key"] for r in outputs["replies"])) == len(outputs["replies"])
    assert set(r["answer"] for r in outputs["requests"]) == set(r["key"] for r in outputs["replies"])
    return rec, asked, logs, extra, outputs


def restore(reader, arm):
    x = copy(reader)
    if arm in fit.ARMS:
        layer = fit.init(reader, arm, reader.device)
        layer.load_state_dict(load_file(str(fit.artifacts(arm)[1])), strict=True)
        x.layer = layer.eval().requires_grad_(False)
    return x


def levels(letters, indices):
    f = deck.face(deck.DEV)
    with np.load(deck.FOLDER / (deck.DEV[0] + ".npz"), allow_pickle=False) as data:
        assert np.array_equal(data["indices"], indices)
        values = []
        for address, pixels in zip(indices, data["pixels"], strict=True):
            c = f.draw(letters[address])
            image = deck.luminance(c)
            assert np.array_equal(np.asarray(deck.panel(image)), pixels)
            values.append(crop.tone(image))
    return np.stack(values)


def separate(readers, folder, clock):
    """The earlier deck uses labels as physical addresses. Only images reach the recognizer."""
    start = perf_counter()
    original = readers["field"]
    device = original.device
    cues = load_file(str(earlier.FEATURES_DIR / "dev.safetensors"), device=str(device))
    seq = earlier.Sequence(device, False, budget=3072)
    assert len(seq.corpus) == 1738284
    photos = cues["measurements"].float()
    index = cues["indices"]
    aux = levels(original.alphabet, index.cpu().numpy())
    table = torch.zeros((earlier.N + 1, fit.source.WIDTH), device=device)
    table[index] = torch.cat((photos, torch.from_numpy(aux).float().to(device)), dim=-1)
    valid = torch.zeros(earlier.N + 1, dtype=torch.bool, device=device)
    valid[index] = True
    clock["deck"] = perf_counter() - start
    answer = {}
    for kind, r in readers.items():
        start = perf_counter()
        ids = torch.full((len(seq.corpus),), -1, dtype=torch.int32, device=device)
        base = table if kind == "tone" else table[:, : crop.FEATURES].contiguous()
        for w, batch in seq.plan:
            address, keep = seq.read(w, batch)
            key = torch.where(address < 0, earlier.N, address)
            y = r.layer(base[key], r.bank, keep)
            _, pred = y.max(-1)
            del y
            loc = seq.location.index_select(0, torch.as_tensor(batch, device=device))[:, 0, None]
            pos = (loc + torch.arange(w, device=device)[None, :])[keep]
            ids[pos] = torch.where(valid[key], pred, earlier.UNK)[keep].int()
        assert not torch.any(ids < 0)
        answer[kind] = ids.cpu().numpy().astype("<u2")
        clock["individual_" + kind] = perf_counter() - start
        print("Separate-cell responses", kind, round(clock["individual_" + kind], 2), flush=True)
    np.savez(folder / "single.npz", **answer)


def intake(camera, archive, items, seen):
    image = archive.read(items["photo"])
    assert sha256(image).hexdigest() == items["photo"]
    try:
        capture, _ = camera.read(image, method="learned")
    except ValueError as exc:
        items["error"] = str(exc)
        return None
    page = capture.folio
    raw = capture.view.text
    if not raw or len(page) != len(raw):
        items["error"] = "No aligned positions"
        return None
    tape = dumps(camera.joint.encode(page))
    code = sha256(tape).hexdigest()
    if code not in seen[1]:
        seen[0].writestr(ZipInfo(code), tape)
        seen[1].add(code)
    items.update(
        file=code,
        source_fp=page.fingerprint,
        turns=int(capture.view.orientation.turns),
        deskew=float(capture.view.deskew),
        transcript=raw,
        layout=[[g.box, g.method, g.line, g.suggested, g.confidence] for g in page.cells],
    )
    return page.strip_labels()


def read_set(camera, readers, asked, logs, extra, dest, times):
    queue = []
    entries = []
    size = 0
    marks = set()

    def finish():
        nonlocal size
        if not queue:
            return
        pages = [p for _, p in queue]
        start = perf_counter()
        measurements = readers["field"].observe(pages)
        torch.cuda.synchronize()
        times["measure"] = times["measure"] + perf_counter() - start
        for mode, r in readers.items():
            start = perf_counter()
            responses = (
                r.project(pages, measurements)
                if mode == "field"
                else crop.project(r, pages, measurements)
            )
            for (row, _), item in zip(queue, responses, strict=True):
                row["proposals"][mode] = item.letters
                row["codes"][mode] = b64encode(item.data).decode("ascii")
            torch.cuda.synchronize()
            times["project_" + mode] += perf_counter() - start
        queue.clear()
        size = 0

    def record(item, kind, ink):
        nonlocal size
        item.update(kind=kind, proposals={}, codes={})
        entries.append(item)
        if ink is not None:
            assert len(ink) == len(item["transcript"]) == len(item["layout"])
            queue.append((item, ink))
            size += len(ink)
            if size >= 5500:
                finish()
        else:
            assert item.get("error")
            item.update(
                file=None,
                layout=[],
                transcript="",
                proposals=dict.fromkeys(READERS, ""),
                codes=dict.fromkeys(READERS, ""),
            )

    for kind, rows, filename in [
        ("article", asked, flow.camera.ROOT / "ink.zip"),
        ("old", logs["sources"], flow.ROOT / "sources.zip"),
    ]:
        with ZipFile(filename) as archive:
            for row in rows:
                item = {k: row[k] for k in ("key", "style", "photo", "file", "layout", "transcript")}
                item["error"] = row.get("error")
                k = item["file"]
                ink = (
                    None
                    if not k
                    else flow.old.inputs.authenticated(camera.joint, archive.read(k), k).strip_labels()
                )
                record(item, kind, ink)
        finish()
        print(kind, len(entries), dict(times), flush=True)
    with ZipFile(test.PIXELS) as archive, ZipFile(dest / "sources.zip", "w") as tape:
        for i, photo in enumerate(extra):
            assert photo["id"] == i
            for style in flow.STYLES:
                item = dict(key=i, style=style, photo=photo["images"][style], error=None)
                start = perf_counter()
                ink = intake(camera, archive, item, (tape, marks))
                times["camera_and_archive"] += perf_counter() - start
                record(item, "additional", ink)
            if (i + 1) % 32 == 0:
                print("Additional", i + 1, dict(times), flush=True)
        finish()
    start = perf_counter()
    for row in entries:
        plan = flow.flow.read(camera.layout, row["transcript"], row["layout"])
        row["versions"] = {
            a: plan.apply("learned", values=v).value
            for a, v in dict(line=row["transcript"], **row["proposals"]).items()
        }
    times["layout"] = perf_counter() - start
    return entries


def questions(versions, asked, codec):
    requests = []
    queries = {}
    for row, meta in zip(versions, asked, strict=True):
        assert row["kind"] == "article" and (row["key"], row["photo"], row["style"]) == (
            meta["key"],
            meta["photo"],
            meta["style"],
        )
        for sensor in fit.ARMS:
            for j, q in enumerate(meta["questions"]):
                request = flow.old.inputs.parallel.reading(row["versions"][sensor], q, meta["lang"])
                prompt, trim = flow.old.inputs.parallel.chat_ids(
                    request, codec, "native", flow.old.CAP["read"]
                )
                tag = flow.identity(prompt)
                assert queries.setdefault(tag, prompt) == prompt
                requests.append(
                    dict(
                        id=row["key"],
                        arm=row["style"] + "-" + sensor,
                        number=j,
                        task="read",
                        answer=tag,
                        lost=trim,
                    )
                )
    return requests, {"read": queries}


@torch.inference_mode()
def main(features, cuts, tone, old):
    begin = perf_counter()
    if not __debug__ or OUT.exists() or ROOT.exists():
        raise ValueError("Do not overwrite signed transcripts")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    fit.source.numerical()
    sig, asked, logs, extra = sign(features, cuts, tone, old)
    times = Counter()
    with fit.source.job(0.78) as run, TemporaryDirectory(dir=m.STORE) as tmp:
        path = Path(tmp)
        t = perf_counter()
        codec, joint = flow.old.lexicon()
        camera = read_lines.Reader.load("print")
        reader = fit.OpticalReader.load(m.PARENT, "field", device=run.device)
        readers = {k: restore(reader, k) for k in READERS}
        times["load"] = perf_counter() - t
        separate(readers, path, times)
        pages = read_set(camera, readers, asked, logs, extra, path, times)
        save_rows(path / "pages.jsonl.gz", pages)
        requests, queries = questions(pages[: len(asked)], asked, codec)
        assert len(requests) == 1376
        save_rows(path / "requests.jsonl.gz", requests)
        core, _ = flow.old.frozen(run.device)
        answers, cost = flow.old.generate(core, codec, joint, queries, path)
        save_rows(path / "replies.jsonl.gz", answers)
        times.update(cost)
        assert sig == sign(features, cuts, tone, old)[0]
        files = {k.name: sha(k) for k in sorted(path.iterdir())}
        assert set(files) == set(FILES)
        rec = dict(
            **sig,
            files=files,
            physical=len(answers),
            logical=len(requests),
            counts=dict(Counter(k["kind"] for k in pages)),
            times=dict(times),
            cost=fit.source.limits(run, begin),
        )
        path.rename(ROOT)
    write(OUT, rec)
    print(sha(OUT), rec["counts"], rec["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
