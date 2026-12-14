"""Generate all direct-entry replies before obtaining any reference answers."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys

import cv2
import torch
from radial.stream_entrance import Lens, Request, VisualDecoder
from radial.stream_selection_base import lexicon, frozen, PIN
from radial.stream_unlabelled_reader import camera
from research import emit_stream_reading_transfer as previous
from research import project_stream_reading_transfer as inputs
from research import score_stream_expansion as selection
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.stream_exam_runtime import bounded, native_reply

LOCAL = selection.LOCAL / "transfer"
PUBLIC = selection.PUBLIC / "transfer"
FROZEN = PUBLIC / "freeze.json"
FOLDER = LOCAL / "release"
HERE = "research/emit_stream_entrance.py"
CAP = previous.CAP
WAYS = ("hard", "mean")
MATS = ("segmented", *WAYS, "hard-swapped", "mean-swapped")
READ = MATS + tuple(k + "-" + v for k in WAYS for v in ("both", "clean", "noisy"))
RULE = "aa11c47449afd20b1b3ca62b67da2f5eca24b616537d6bd7a46c7617feca4abe"
SOURCE = "7db60d6ecc956ec7267306a80e4b949022b9e7655eb06419541382fccfd0262b"
CONTROL = "75f39daf0aff4fe45ad91c0a86e90691dbf730ecf24fa77c164d208df3bb004f"
OLD_RESULT = "c1de6cc4dbb8c02d09d45fe74c8fb7ffcae6e47adbac904951cdddbc6ed538ba"
OLD_CHECK = "99b03761b3590823438f68f5b15fc5fc507b787ca108406593ec4e0ac429f156"
CONTENT = "98a8610970c14f524eee185ad878089606640f45f643d7419a31011d3780485c"
CHECK = "9c07620364a4e69b166b293cdefe586be71407b38bcadfb44bcc60f531d800bc"
FILES = {"requests.jsonl.gz", "replies.jsonl.gz", "pixels.zip", "slots.jsonl.gz", "means.f32"}


def bind():
    return previous.pins() | {
        k: sha(k)
        for k in [
            HERE,
            previous.HERE,
            selection.ORDER,
            "radial/stream_entrance.py",
            "radial/stream_unlabelled_reader.py",
            "radial/stream_batch.py",
            "radial/stream_decoding.py",
            "radial/stream_output.py",
            "radial/stream_language.py",
            "radial/stream_expansion.py",
            "research/stream_foreign_features.py",
        ]
    }


def lineage(rule):
    data = selection.verify(CONTENT)
    check = selection.PUBLIC / "verification.json"
    state = read(check)
    assert rule == RULE == sha(PUBLIC / "design.md") and sha(check) == CHECK
    assert state["choice"] == data["decision"]["choice"] == "tied" and state["scores"] == CONTENT
    assert sha(previous.FROZEN) == CONTROL and sha(inputs.PUBLIC / "result.json") == OLD_RESULT
    assert sha(inputs.PUBLIC / "confirmation.json") == OLD_CHECK
    return inputs.check(SOURCE)


def project(lens, bank, dest):
    def groups():
        batch = []
        size = 0
        for k, row in bank.items():
            if batch and (size + len(row) > 8192 or len(batch) >= 96):
                yield batch
                batch = []
                size = 0
            size += len(row)
            batch.append(k)
        if batch:
            yield batch

    seen = {}
    index = []
    with (dest / "means.f32").open("xb") as stream:
        for group in groups():
            values = lens.observe(bank[k] for k in group)
            for k, r in zip(group, values, strict=True):
                assert len(r.pictures) == len(bank[k])
                assert r.pictures.fingerprint == bank[k].fingerprint
                assert all(g.text is None for g in r.pictures.cells)
                blob = r.mean.contiguous().cpu().numpy().astype("<f4", copy=False).tobytes()
                assert len(blob) == 640 * 4 * len(r.top)
                index.append(
                    dict(
                        packet=k,
                        pixels=r.pictures.fingerprint,
                        counts=r.counts,
                        top=r.top,
                        offset=stream.tell(),
                        mean=sha256(blob).hexdigest(),
                    )
                )
                stream.write(blob)
                seen[k] = r
    save_rows(dest / "slots.jsonl.gz", index)
    assert len(seen) == len(bank)
    return seen


def fields(task, lang, src, q):
    if task == "read":
        # Separate encodings make the physical-field seam explicit and auditable.
        suffix = inputs.parallel.reading("", "", lang)
        assert suffix.startswith("\n\n")
        return (src, "\n", q, suffix[1:])
    assert task == "translate"
    prefix = inputs.parallel.translation("", lang)
    assert prefix.endswith("\n")
    return (prefix, src)


def prepare(rows, v, j, arm, runs, codec):
    task = v["task"]
    q = v["questions"][j] if task == "read" else ""
    if arm == "segmented":
        parts = fields(task, v["lang"], v["source"], q)
        body = "".join(parts)
        assert v["prompts"][j] == inputs.parallel.chat_ids(body, codec, "native", CAP[task])[0]
        return Request.assemble(parts, codec, "hard", CAP[task]), None, None
    m, _, treatment = arm.partition("-")
    physical = rows[v["donor"]] if treatment == "swapped" else v
    address = physical["print"]
    ask = None
    if treatment == "both":
        ask = v["ask"][j]
        q = runs[ask]
    elif treatment in inputs.FORMATS:
        address = v["camera"][treatment]["file"]
        if not address:
            return None, None, None
    else:
        assert treatment in ("", "swapped")
    parts = fields(task, v["lang"], runs[address], q)
    return Request.assemble(parts, codec, m, CAP[task]), address, ask


def prefix(request):
    return dict(
        ids=request.prompt.ids,
        clips=[
            dict(
                left=p.left,
                n=len(p.vectors),
                digest=sha256(
                    p.vectors.contiguous().cpu().numpy().astype("<f4", copy=False).tobytes()
                ).hexdigest(),
            )
            for p in request.clips
        ],
    )


def prompts(codec, articles, runs):
    rows = {r["id"]: r for r in articles}
    pool = defaultdict(list)
    cases = []
    for v in articles:
        task = v["task"]
        for j in range(len(v["prompts"])):
            for arm in READ if task == "read" else MATS:
                x, src, question = prepare(rows, v, j, arm, runs, codec)
                idx = len(cases)
                rec = dict(
                    index=idx, id=v["id"], number=j, task=task, arm=arm, source=src, question=question
                )
                if x is None:
                    cases.append(dict(**rec, lost=0, answer=None))
                    continue
                key = str(idx)
                pool[task].append((key, x))
                cases.append(dict(**rec, answer=key, lost=x.lost, prefix=prefix(x)))
    assert len(cases) == 344 * len(READ) + 256 * len(MATS)
    return cases, pool


def generate(engine, joint, pool, dest):
    timing = {}
    out = []
    seen = set()
    with ZipFile(dest / "pixels.zip", "x") as archive:
        for task, items in pool.items():
            cap = CAP[task]
            t = perf_counter()
            replies = [None] * len(items)
            sizes = [len(x.prompt.ids) for k, x in items]
            for batch in bounded(sizes, positions=8192, max_batch=48):
                results = engine.group([items[j][1] for j in batch], cap)
                for j, r in zip(batch, results, strict=True):
                    replies[j] = native_reply(r, False)
            torch.cuda.synchronize()
            timing[task] = perf_counter() - t
            t = perf_counter()
            for (key, request), reply in zip(items, replies, strict=True):
                assert 0 < len(reply["ids"]) <= cap
                wire, digest = previous.physical(joint, reply)
                if digest not in seen:
                    archive.writestr(ZipInfo(digest), wire)
                    seen.add(digest)
                out.append(dict(**reply, key=key, task=task, wire=digest))
            timing[task + "_pictures"] = perf_counter() - t
            print("emitted", task, len(items), timing, flush=True)
    return out, timing


def verify(pin):
    if not __debug__ or sha(FROZEN) != pin:
        raise ValueError("Require the joint output seal")
    x = read(FROZEN)
    assert x["pins"] == bind() and x["model"] == PIN and x["source"] == SOURCE
    assert x["control"] == CONTROL and x["content"] == CONTENT and x["audit"] == CHECK
    articles = lineage(x["rule"])
    assert set(x["files"]) == FILES and all(sha(FOLDER / k) == v for k, v in x["files"].items())
    data = []
    for tag in ("requests", "replies", "slots"):
        k = tag + ".jsonl.gz"
        data.append(list(load_rows(FOLDER / k, x["files"][k])))
        assert len(data[-1]) == x["counts"][tag]
    return x, articles, *data


@torch.inference_mode()
def main(rule):
    start = perf_counter()
    if not __debug__ or FROZEN.exists() or FOLDER.exists():
        raise ValueError("Need unused output locations")
    cv2.setNumThreads(1)
    articles = lineage(rule)
    pins = bind()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    LOCAL.mkdir(exist_ok=True)
    with job(0.80) as run, TemporaryDirectory(dir=LOCAL) as scratch:
        if run.world != 1 or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("Use one 4090")
        dest = Path(scratch)
        t = perf_counter()
        codec, joint = lexicon()
        bank = inputs.load_ink(joint, articles)
        load = perf_counter() - t
        t = perf_counter()
        net, weights = frozen(run.device)
        reader = selection.restore("tied", run.device)
        lens = Lens(camera(device=run.device), reader, net.dic())
        engine = VisualDecoder(net, codec, joint.alphabet)
        torch.cuda.synchronize()
        restore = perf_counter() - t
        t = perf_counter()
        slots = project(lens, bank, dest)
        q, items = prompts(codec, articles, slots)
        save_rows(dest / "requests.jsonl.gz", q)
        torch.cuda.synchronize()
        encode = perf_counter() - t
        counts = dict(
            requests=len(q),
            slots=len(slots),
            lost=sum(v["lost"] > 0 for v in q),
            cells=sum(map(len, bank.values())),
            vectors=sum(len(v.top) for v in slots.values()),
        )
        print("inputs", counts, load, restore, encode, flush=True)
        records, clocks = generate(engine, joint, items, dest)
        save_rows(dest / "replies.jsonl.gz", records)
        counts["replies"] = len(records)
        files = {f.name: sha(f) for f in sorted(dest.iterdir())}
        assert set(files) == FILES and pins == bind() and lineage(rule) == articles
        resources_used = resources(start)
        assert resources_used["wall_seconds"] < 10800 and resources_used["allocated"] < 21 * 2**30
        assert resources_used["cgroup_peak"] < 20 * 2**30 and not resources_used["swap"]
        dest.rename(FOLDER)
        write(
            FROZEN,
            dict(
                pins=pins,
                model=PIN,
                language=weights,
                source=SOURCE,
                control=CONTROL,
                content=CONTENT,
                audit=CHECK,
                counts=counts,
                files=files,
                rule=rule,
                timing=dict(load=load, restore=restore, visual=encode, **clocks),
                cost=resources_used,
            ),
        )
        print(sha(FROZEN), resources_used, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
