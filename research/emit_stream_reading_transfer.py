"""Turn anonymous source images into actual native assistant replies. Never load target texts."""

from __future__ import annotations
from base64 import b64encode
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
import torch

from radial.stream_codec import LIMIT
from radial.stream_selection_base import lexicon, frozen, PIN
from radial.stream_optical_words import OpticalReader, NAMES
from radial.stream_exchange import dumps

from research import project_stream_reading_transfer as inputs
from research import choose_stream_reading_layer as learning
from research import recount_stream_reading_layer as recount
from research.stream_legend import sha, read, write
from research.stream_exam_runtime import Evaluation
from research.stream_exam_kit import System, save_rows, load_rows
from research.stream_runtime import job
from research.stream_foreign_features import resources

HERE = "research/emit_stream_reading_transfer.py"
FROZEN = inputs.PUBLIC / "freeze.json"
FOLDER = inputs.LOCAL / "release"
CAP = {"read": 48, "translate": 192}
MATS = ("typed", *NAMES, "swapped", "omitted")
READ = (*MATS, "both", *(m + "-" + s for m in inputs.FORMATS for s in ("camera", "projection")))


def pins():
    return {
        p: sha(p)
        for p in (
            HERE,
            inputs.HERE,
            learning.HERE,
            recount.HERE,
            "radial/stream_optical_words.py",
            "radial/stream_reading_pixels.py",
            "radial/stream_typebank.py",
            "radial/stream_reading_layer.py",
            "radial/stream_selection_base.py",
            "radial/stream_codec.py",
            "radial/stream_actions.py",
            "radial/stream_exchange.py",
            "radial/stream_factor_code.py",
            "radial/stream_folio.py",
            "radial/stream_tape.py",
            "research/stream_runtime.py",
            "research/stream_parallel.py",
            "research/stream_exam_runtime.py",
            "research/stream_exam_kit.py",
            "research/stream_choice_roster.py",
            "research/stream_reply_roster.py",
        )
    }


def lineage(source, choice, replay):
    if not replay or sha(recount.FILE) != replay or read(recount.FILE)["source"] != choice:
        raise ValueError("External independent result required")
    weights = learning.authenticate(choice)
    selected = weights["decision"]["preference"]
    assert read(recount.FILE)["preferred"] == selected
    article = inputs.check(source)
    return selected, article


def projection(choice, selected, articles, joint, device):
    ts = perf_counter()
    sheets = inputs.load_ink(joint, articles)
    keyset = list(sheets)
    fixed = set()
    for r in articles:
        fixed.add(r["print"])
    visual = OpticalReader.load(choice, "reference", device=device)
    times = dict(setup=perf_counter() - ts)
    t = perf_counter()
    images = visual.observe(sheets.values())
    features = dict(zip(keyset, images, strict=True))
    times["observation"] = perf_counter() - t
    print("ink", len(features), sum(map(len, images)), times, flush=True)
    records = {}
    for m in NAMES:
        t = perf_counter()
        reader = visual if m == "reference" else OpticalReader.load(choice, m, device=device)
        times[m + "_load"] = perf_counter() - t
        active = [k for k in keyset if m == selected or k in fixed]
        start = perf_counter()
        results = reader.project([sheets[k] for k in active], [features[k] for k in active])
        armed = 0
        for k, z in zip(active, results, strict=True):
            assert z.original is sheets[k] and z.alphabet == reader.digest == visual.digest
            assert len(z.letters) == len(sheets[k]) and z.original.project() == "\ufffc" * len(z.letters)
            p = np.array([z.probability, z.rival], dtype="<f4")
            records[m, k] = dict(
                model=m,
                address=k,
                source=z.original.fingerprint,
                text=z.letters,
                code=b64encode(z.data).decode("ascii"),
                belief=b64encode(p.tobytes()).decode("ascii"),
            )
            armed += len(z.letters)
        times[m + "_seconds"] = perf_counter() - start
        times[m + "_positions"] = armed
        print(m, len(active), armed, round(times[m + "_seconds"], 2), flush=True)
    return records, times


def query(rows, letters, name, chosen, source, j):
    def visible(item):
        return letters[chosen, item["print"]]["text"]

    text = source["source"]
    read = source["task"] == "read"
    q = source["questions"][j] if read else ""
    if name in NAMES:
        text = letters[name, source["print"]]["text"]
    elif name == "swapped":
        text = visible(rows[source["donor"]])
    elif name == "omitted":
        text = ""
    elif name == "both":
        assert read
        q = letters[chosen, source["ask"][j]]["text"]
        text = visible(source)
    elif name != "typed":
        treatment, reader = name.split("-")
        image = source["camera"][treatment]
        if not image["file"]:
            return None
        if reader == "camera":
            text = image["transcript"]
        else:
            assert reader == "projection"
            text = letters[chosen, image["file"]]["text"]
        if not text:
            return None
    return (
        inputs.parallel.reading(text, q, source["lang"])
        if read
        else inputs.parallel.translation(text, source["lang"])
    )


def questions(codec, articles, letters, chosen):
    rows = {r["id"]: r for r in articles}
    req = []
    pool = defaultdict(dict)
    shown = Counter()
    for item in articles:
        task = item["task"]
        for j, typed in enumerate(item["prompts"]):
            for name in READ if task == "read" else MATS:
                body = query(rows, letters, name, chosen, item, j)
                rec = dict(id=item["id"], number=j, arm=name, task=task)
                if body is None:
                    req.append(dict(**rec, lost=0, answer=None))
                    continue
                prompt, lost = inputs.parallel.chat_ids(body, codec, "native", CAP[task])
                assert len(prompt) + CAP[task] <= 1024
                if name == "typed" and typed != prompt:
                    raise ValueError("Original typed prompt changed")
                token = sha256(np.asarray(prompt, dtype="<i4").tobytes()).hexdigest()
                if token in pool[task]:
                    assert pool[task][token] == prompt
                    shown[task + "_reused"] += 1
                pool[task][token] = prompt
                req.append(dict(**rec, lost=lost, answer=token))
                shown[task + "_admitted"] += 1
                shown[task + "_left_trim"] += int(lost > 0)
        shown[task + "_units"] += 1
    assert len(req) == 344 * len(READ) + 256 * len(MATS)
    return req, pool, dict(shown)


def physical(joint, response):
    # Recover each step's *action* from its physical form before joining byte
    # runs, so an arbitrary BPE cut cannot silently change the tokenization.
    alpha = joint.alphabet
    tokens = response["ids"]
    if not tokens or any(x < 0 or x >= LIMIT for x in tokens[:-1]):
        raise ValueError("Malformed role history")
    sequence = [alpha.feedback(x) for x in tokens]
    assert sequence == tokens
    data = b"".join(alpha.words[x] for x in sequence if x < LIMIT)
    display = alpha.spelling.render(data)
    p = dumps(joint.encode(display))
    digest = inputs.packets.h(p)
    back = inputs.authenticated(joint, p, digest)
    assert display.fingerprint == back.fingerprint and alpha.spelling.bytes(back) == data
    assert data.decode("utf8", errors="replace") == response["text"]
    assert all(a.rgba == b.rgba for a, b in zip(display.cells, back.cells, strict=True))
    return p, digest


@torch.inference_mode()
def generate(net, codec, joint, pool, dest):
    evaluation = Evaluation(System("chosen", PIN, codec, net, None, "ordinary"))
    results = []
    rendered = set()
    timing = Counter()
    with ZipFile(dest / "pixels.zip", "w") as archive:
        for group, orders in pool.items():
            now = perf_counter()
            prompts = list(orders.values())
            outputs = evaluation.free(prompts, CAP[group])
            torch.cuda.synchronize()
            timing[group] = perf_counter() - now
            now = perf_counter()
            for (uid, prompt), record in zip(orders.items(), outputs, strict=True):
                assert 0 < len(record["ids"]) <= CAP[group]
                blob, k = physical(joint, record)
                if k not in rendered:
                    archive.writestr(ZipInfo(k), blob)
                    rendered.add(k)
                results.append(dict(**record, key=uid, task=group, prompt=prompt, wire=k))
            timing[group + "_visual"] = perf_counter() - now
            print("free", group, len(prompts), len(rendered), timing, flush=True)
    return results, dict(timing)


def verify(pin):
    if not pin or not __debug__ or sha(FROZEN) != pin:
        raise ValueError("Joint image-to-text release required")
    result = read(FROZEN)
    assert result["pins"] == pins() and result["model"] == PIN
    chosen, article = lineage(result["materials"], result["choice"], result["replay"])
    assert result["selected"] == chosen
    files = result["files"]
    assert set(files) == {"requests.jsonl.gz", "replies.jsonl.gz", "readings.jsonl.gz", "pixels.zip"}
    assert all(sha(FOLDER / f) == h for f, h in files.items())
    records = []
    for label in ("requests", "replies", "readings"):
        f = label + ".jsonl.gz"
        values = list(load_rows(FOLDER / f, files[f]))
        assert len(values) == result["counts"][label]
        records.append(values)
    return result, article, *records


def main(source, choice, replay):
    start = perf_counter()
    cv2.setNumThreads(1)
    if FOLDER.exists() or FROZEN.exists():
        raise FileExistsError("Keep the terminal release")
    selected, articles = lineage(source, choice, replay)
    before = pins()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    with job(0.80) as run, TemporaryDirectory(dir=inputs.LOCAL) as tmp:
        dest = Path(tmp)
        if run.world != 1 or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("Need a single 4090")
        codec, joint = lexicon()
        projected, clock = projection(choice, selected, articles, joint, run.device)
        save_rows(dest / "readings.jsonl.gz", projected.values())
        req, pairs, totals = questions(codec, articles, projected, selected)
        save_rows(dest / "requests.jsonl.gz", req)
        init = perf_counter()
        net, bank = frozen(run.device)
        torch.cuda.synchronize()
        clock["language_load"] = perf_counter() - init
        output, wall = generate(net, codec, joint, pairs, dest)
        save_rows(dest / "replies.jsonl.gz", output)
        files = {p.name: sha(p) for p in sorted(dest.iterdir())}
        assert pins() == before and lineage(source, choice, replay) == (selected, articles)
        cost = resources(start)
        assert (
            cost["allocated"] <= 21 * 2**30
            and cost["wall_seconds"] <= 10800
            and cost["cgroup_peak"] <= 20 * 2**30
            and not cost["swap"]
        )
        summary = dict(
            materials=source,
            choice=choice,
            replay=replay,
            model=PIN,
            selected=selected,
            pins=before,
            files=files,
            counts=dict(requests=len(req), replies=len(output), readings=len(projected), **totals),
            caps=CAP,
            language=bank,
            timing={**clock, **wall},
            cost=cost,
        )
        dest.rename(FOLDER)
        write(FROZEN, summary)
        print(sha(FROZEN), summary["counts"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
