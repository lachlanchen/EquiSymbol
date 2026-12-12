"""Uncued answers on the matched subset of previously captured native questions.

Read no answer keys. The private rows contain greedy actions and their stops.
Verify capacities before generation. Every emitted action crosses the balanced
carrier before it can enter the following model state.
"""

from __future__ import annotations
import hashlib
import sys
import time
import cv2
import numpy as np
import torch
from radial.stream_foreign_decode import Request, Decoder
from radial.stream_foreign_words import bind, native_message, CONTEXT, FIRST
from radial.stream_partner import STOPS
from radial.stream_local_words import Bound
from radial.stream_foreign_vision import observe
from radial.stream_atlas import normalize, luminance
from radial.stream_folio import Folio
from research.train_stream_interleaved import load_reader
from research.train_stream_foreign import frozen, resume_reader, bindings
from research.stream_foreign_features import gpu, resources, LIMIT as MEMORY
from research.stream_foreign_material import lexicons
from research.stream_foreign_panel import verify, FOLD, PUBLIC, LIMIT
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, read, write
from research.stream_interleaved_panel import requests, images

FREEZE = PUBLIC / "freeze.json"
CONDITIONS = ("direct", "hidden", "noid", "handles")
FAMILY = {"direct": ("direct", "hidden", "noid"), "handles": ("handles",)}
BATCH = 24
PADDED = 6144


def producers():
    return bindings() | {
        p: sha(p)
        for p in (
            "research/stream_foreign_panel.py",
            "research/emit_stream_foreign.py",
            "research/stream_exam_kit.py",
            "radial/stream_foreign_vision.py",
            "radial/stream_factor_code.py",
            "radial/stream_atlas.py",
            "radial/stream_tape.py",
            "tests/test_emit_stream_foreign.py",
        )
    }


def file(key):
    if key not in CONDITIONS:
        raise ValueError("wrong condition")
    return FOLD / (key + ".jsonl.gz")


def make_requests(native, partner, rows, handles):
    result = []
    for r in rows:
        source = Bound(tuple(r["visual"]), (), tuple(r["objects"]))
        message = native_message(native, source)
        if message.answer is not None:
            raise ValueError("response in request")
        try:
            q = bind(partner.alphabet.encode, message, handles=handles)
        except ValueError as err:
            if str(err) != "local word context exceeded":
                raise
            q = None
        if q is not None:
            if q.objects != source.objects or q.target:
                raise RuntimeError("different local images")
            if len(q.prompt) + LIMIT - 1 > CONTEXT:
                q = None
        result.append(q)
    return result


def groups(prompts):
    indices = sorted(
        (i for i, r in enumerate(prompts) if r is not None), key=lambda i: len(prompts[i].prompt)
    )
    pending = []
    for j in indices:
        if pending and (
            len(pending) >= BATCH or (len(pending) + 1) * (len(prompts[j].prompt) + LIMIT) > PADDED
        ):
            yield pending
            pending = []
        pending.append(j)
    if pending:
        yield pending


def fingerprint(code, entry):
    if entry is None:
        return None
    h = hashlib.sha256(code.pack(entry.prompt))
    h.update(np.asarray(entry.objects, dtype="<u4").tobytes())
    return h.hexdigest()


class Feedback:
    def __init__(self, code):
        self.code = code
        self.words = 0
        self.pictures = 0
        self.checks = 0

    def __call__(self, t, picked, ended):
        k, _ = self.code.pass_through(picked.tolist())
        self.words += len(k) - int(ended.sum())
        self.pictures += sum(i >= FIRST for i in k)
        self.checks += len(k)
        return picked.new_tensor(k)


def stop(actions):
    if not actions or len(actions) > LIMIT or any(t in STOPS for t in actions[:-1]):
        raise ValueError("invalid action count or interior stop")
    if actions[-1] in STOPS:
        return "eos"
    if len(actions) != LIMIT:
        raise ValueError("premature termination")
    return "cap"


def generate(run, prompts, model, vector, partners, rows):
    if run not in CONDITIONS or model.reader.handles != (run == "handles"):
        raise ValueError("incorrect condition")
    t = time.perf_counter()
    out = [None] * len(rows)
    steps = 0
    count = 0
    skipped = 0
    wire = Feedback(partners.code)
    for i, x in enumerate(prompts):
        if x is None:
            skipped += 1
            out[i] = dict(
                id=rows[i]["id"],
                source=rows[i]["bank"],
                prompt=None,
                length=None,
                actions=[],
                stop="capacity",
            )
    for ix in groups(prompts):
        recs = [prompts[j] for j in ix]
        batch = Request.batch(recs, vector, vector.device)
        answers = model.generate(batch, LIMIT, wire=wire, hide=run == "hidden", noid=run == "noid")
        for j, p, acts in zip(ix, recs, answers, strict=True):
            steps += len(acts)
            out[j] = dict(
                id=rows[j]["id"],
                source=rows[j]["bank"],
                prompt=fingerprint(partners.code, p),
                length=len(p.prompt),
                actions=acts,
                stop=stop(acts),
            )
        count += 1
        if count % 20 == 0:
            print("answers", run, count, steps, round(time.perf_counter() - t, 2), flush=True)
    if vector.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t
    if (
        any(x is None for x in out)
        or steps != wire.words
        or sum(i >= FIRST for line in out for i in line["actions"]) != wire.pictures
    ):
        raise ValueError("action feedback not verified")
    return out, dict(
        seconds=elapsed,
        actions=steps,
        returned_pictures=wire.pictures,
        batches=count,
        capacity=skipped,
        feedback=wire.words,
        transport_including_padding=wire.checks,
        requests=len(out),
    )


def raw_input(panel, indices):
    glyphs = images(panel)
    source = requests(panel, glyphs)
    selected = [source[i] for i in indices]
    if any(r["bank"] != Folio(tuple(glyphs[i] for i in r["objects"])).fingerprint for r in selected):
        raise ValueError("source pictures changed")
    return glyphs, selected


def embed(net, stroke, glyphs, rows):
    indices = sorted({i for r in rows for i in r["objects"]})
    raw = np.stack([normalize(luminance(glyphs[i])) for i in indices])
    ink = torch.from_numpy(raw).cuda()
    z = observe(net.model.visual, stroke, ink, chunk=256)
    vectors = z.new_zeros((len(glyphs), z.size(-1)))
    vectors[torch.tensor(indices, device=z.device)] = z
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite observation")
    return vectors, dict(
        distinct=len(indices),
        blank=int((raw.max((1, 2)) == 0).sum()),
        images=len(glyphs),
        input_sha=hashlib.sha256(raw.data).hexdigest(),
        vectors=hashlib.sha256(z.cpu().contiguous().numpy().data).hexdigest(),
        zero_missing=bool(vectors[indices].eq(z).all()),
        shape=list(z.shape),
    )


def result(arm):
    if arm not in FAMILY:
        raise ValueError("unknown arm")
    return PUBLIC / ("replies-" + arm + ".json")


def authorize(pin, mode):
    h = read(result(mode))
    if (
        h["bindings"] != producers()
        or h["panel"] != pin
        or set(h["files"]) != set(FAMILY[mode])
        or h["mode"] != mode
        or any(sha(file(k)) != p for k, p in h["files"].items())
        or h["resources"]["swap"] != 0
        or h["resources"]["allocated"] > MEMORY
    ):
        raise ValueError("incomplete output arm")
    return h


@torch.inference_mode()
def emit(arm, pin):
    started = time.perf_counter()
    if result(arm).exists() or any(file(s).exists() for s in FAMILY[arm]):
        raise FileExistsError("existing release")
    binding = producers()
    cv2.setNumThreads(1)
    gpu()
    fixed, panel, indices = verify(pin)
    glyphs, rows = raw_input(panel, indices)
    native, partner = lexicons()
    prompts = make_requests(native, partner, rows, arm == "handles")
    ready = time.perf_counter()
    net = frozen()
    language = net.model.language_model
    stroke = load_reader(fixed["atlas"], "cuda")
    adapter, h = resume_reader(arm, fixed["training"][arm], language, "cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    vectors, planes = embed(net, stroke, glyphs, rows)
    if vectors.size(1) != h["base"]["width"] or not planes["zero_missing"]:
        raise ValueError("incompatible representation")
    torch.cuda.synchronize()
    encoded = time.perf_counter() - start
    print("optics", arm, encoded, planes["shape"], flush=True)
    model = Decoder(language, adapter)
    accounts = {}
    prints = {}
    for run in FAMILY[arm]:
        answers, report = generate(run, prompts, model, vectors, partner, rows)
        accounts[run] = report
        prints[run] = save_rows(file(run), answers)
        print("finish", run, report, flush=True)
    stats = resources(started)
    if (
        stats["swap"]
        or stats["allocated"] > MEMORY
        or binding != producers()
        or stats["wall_seconds"] > 7200
    ):
        raise RuntimeError("resources or source drift")
    write(
        result(arm),
        dict(
            mode=arm,
            panel=pin,
            files=prints,
            bindings=binding,
            counts=accounts,
            parameters=h["parameters"],
            frozen=h["base"],
            prepare_seconds=ready - started,
            load_seconds=start - ready,
            optical_seconds=encoded,
            observation=planes,
            resources=stats,
        ),
    )
    print("closed", arm, sha(result(arm)), stats, flush=True)


def close(pin, direct, handles):
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    _, _, ids = verify(pin)
    if sha(result("direct")) != direct or sha(result("handles")) != handles:
        raise ValueError("wrong emissions")
    a, b = [authorize(pin, k) for k in FAMILY]
    if a["observation"] != b["observation"] or a["frozen"] != b["frozen"]:
        raise ValueError("models saw different images")
    h = a["files"] | b["files"]
    write(
        FREEZE,
        dict(
            panel=pin,
            files=h,
            replies=dict(direct=direct, handles=handles),
            n=len(ids),
            bindings=producers(),
            limit=LIMIT,
        ),
    )
    print("sealed", sha(FREEZE))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "close":
        close(*args)
    else:
        emit(cmd, *args)
