"""One offline middle-layer pass, with answer-free inputs and causal right padding."""

from hashlib import sha256
from itertools import islice
from importlib.metadata import version
from time import perf_counter
import sys

import numpy as np
from safetensors import safe_open
import torch

from radial.ilm.mentor import WIDTH, BASIS, Link, projection, transfer
from research import ilm_semantic_pages as pages
from research.train_stream_glance import resources
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_legend import sha, read, write

LAYERS = 14
DEPTH = 1024
ROWS = 256
TOKEN_LIMIT = 8192
MAX_BATCH = 32
CODE = (
    "research/ilm_mentor_targets.py",
    "research/train_stream_glance.py",
    "research/stream_foreign_features.py",
    "research/train_stream_corpus.py",
    "research/stream_runtime.py",
    *pages.CODE,
)
REPORT = pages.PUBLIC / "mentor.json"
VALUES = pages.PRIVATE / "marks.f16"
FIRST = pages.PRIVATE / "offsets.npy"
HISTORY = pages.PRIVATE / "teacher-pages.json"


def pins():
    from transformers.models.qwen3 import modeling_qwen3

    return dict(
        depth=LAYERS,
        basis=BASIS,
        projection=sha256(projection().numpy().tobytes()).hexdigest(),
        width=WIDTH,
        code={p: sha(p) for p in CODE},
        limit=TOKEN_LIMIT,
        rows=ROWS,
        batch=MAX_BATCH,
        transformers=version("transformers"),
        torch=str(torch.__version__),
        decoder=sha(modeling_qwen3.__file__),
    )


def teacher(device):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3Model

    cfg = Qwen3Config.from_json_file(str(pages.CHECKPOINT / "config.json"))
    assert cfg.num_hidden_layers == 2 * LAYERS and cfg.hidden_size == DEPTH
    cfg.num_hidden_layers = LAYERS
    cfg.layer_types = cfg.layer_types[:LAYERS]
    cfg.use_cache = False
    cfg._attn_implementation = "sdpa"
    # The pre-final residual is also the input to the next transformer block.
    # Discard unneeded blocks, final normalization, and the vocabulary output.
    model = Qwen3Model(cfg)
    model.norm = torch.nn.Identity()
    with safe_open(pages.WEIGHT, framework="pt", device="cpu") as base:
        state = {k: base.get_tensor("model." + k) for k in model.state_dict()}
    model.load_state_dict(state, strict=True, assign=True)
    # Casting the whole model to bf16 would also quantize rotary frequencies.
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert model.rotary_emb.inv_freq.dtype == torch.float32
    return model.eval().requires_grad_(False).to(device=device)


def batches(it):
    while group := list(islice(it, ROWS)):

        def cost(row):
            return len(row[3]) + 1 + len(row[4])

        group.sort(key=cost, reverse=True)
        while group:
            n = min(MAX_BATCH, TOKEN_LIMIT // cost(group[0]))
            if n < 1:
                raise IndexError("Teacher budget too small")
            yield group[:n]
            group = group[n:]


def batch(rows, sep, blank):
    b = len(rows)
    width = max(len(q) + 1 + len(p) for _, _, _, q, p, _ in rows)
    ids = np.full((2 * b, width), blank, dtype=np.int64)
    links, starts = [], []
    for j, (_, _, n, q, p, intervals) in enumerate(rows):
        if not q or not p or len(p) != len(intervals):
            raise ValueError("Misaligned pair")
        ids[j, : len(q)] = q
        for loc in (j, j + b):
            ids[loc, len(q)] = sep
            ids[loc, len(q) + 1 : len(q) + 1 + len(p)] = p
        links.append(Link.of(n, intervals))
        starts.append(len(q) + 1)
    return torch.from_numpy(ids), links, starts


def audit(rows, links, starts, h, states, basis, records):
    for i, (link, t) in enumerate(zip(links, starts, strict=True)):
        j = rows[i][0]
        if j >= 16:
            continue
        # A dense double-precision matrix on CPU uses one row per address.
        # Count sparse repeats independently from the original offsets.
        a, b = h[i], h[i + len(rows)]
        dense = np.zeros((link.width, link.entries), dtype=np.float64)
        for col, (u, v) in enumerate(rows[i][-1]):
            dense[u:v, col] = 1
        count = dense.sum(1, keepdims=True)
        dense /= np.maximum(1, count)
        x = (a.float() - b.float())[t : t + link.entries].cpu().numpy()
        value = dense @ x
        ok = count[:, 0] > 0
        value[ok] -= value[ok].mean(0)
        y = value @ basis.cpu().numpy()
        unit = y / np.maximum(1e-12, np.linalg.norm(y, axis=1, keepdims=True))
        actual = states[i, : link.width].cpu().numpy()
        err = float(np.abs(unit - actual).max())
        if not err < 5.0e-5:
            raise ArithmeticError(("Dense alignment differs", j, err))
        records[j] = dict(
            length=len(unit), max_abs=err, stored=sha256(actual.astype("<f2").tobytes()).hexdigest()
        )


def assets():
    return {p.name: sha(p) for p in (FIRST, VALUES, HISTORY)}


def verify(pin):
    if not pin or not __debug__ or sha(REPORT) != pin:
        raise ValueError("Missing independent teacher digest")
    item = read(REPORT)
    if item["files"] != assets() or item["bindings"] != pins() or sha(pages.REPORT) != item["pages"]:
        raise ValueError("Changed teacher")
    return item


@torch.inference_mode()
def main(pin):
    start = perf_counter()
    if any(p.exists() for p in (REPORT, FIRST, VALUES, HISTORY)):
        raise FileExistsError(REPORT)
    doc = pages.verify(pin)
    code = pins()
    total = sum(v["marks"] for v in doc["counts"].values())
    seq = pages.load_rows(pages.STORE, doc["inputs"])
    with job(0.61) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        board = energy(owner.gpus)
        torch.manual_seed(BASIS)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        model = teacher(owner.device)
        dim = sum(p.numel() for p in model.parameters())
        basis = projection().to(owner.device)
        log = []
        checks = {}
        first = np.full(doc["requests"], -1, dtype="<i8")
        pos = dead = padded = 0
        since = perf_counter()
        with VALUES.open("xb") as stream:
            for it, items in enumerate(batches(seq)):
                data, links, starts = batch(items, doc["separator"], doc["blank"])
                padded += data.numel()
                r = model(
                    input_ids=data.to(owner.device), use_cache=False, return_dict=True
                ).last_hidden_state
                assert r.shape == (*data.shape, DEPTH)
                f, e = r.chunk(2)
                states = transfer(f, e, links, starts, basis)
                audit(items, links, starts, r, states, basis, checks)
                y = states.half().cpu().numpy()
                if not np.isfinite(y).all():
                    raise ValueError("Nonfinite effect")
                for row, values in zip(items, y, strict=True):
                    j, q, n = row[:3]
                    assert first[j] == -1
                    first[j] = pos
                    pos += n
                    selected = values[:n]
                    dead += int((selected == 0).all(1).sum())
                    stream.write(selected.tobytes())
                if not it % 128:
                    cost = resources(start)
                    assert 0 < cost["allocated"] < 18 * 2**30 and cost["swap"] == 0
                    elapsed = perf_counter() - since
                    log.append(dict(batch=it, seconds=elapsed, sites=pos))
                    print(it, pos, round(elapsed, 2), cost["allocated"], flush=True)
        torch.cuda.synchronize()
        stop = perf_counter()
        last = energy(owner.gpus)
        assert (
            len(checks) == 16
            and pos == total
            and (first >= 0).all()
            and VALUES.stat().st_size == 2 * total * WIDTH
        )
        np.save(FIRST, first, allow_pickle=False)
        write(HISTORY, log)
        result = dict(
            pages=pin,
            bindings=code,
            files=assets(),
            parameters=dim,
            stored=VALUES.stat().st_size,
            requests=len(first),
            marks=pos,
            empty=dead,
            batches=it + 1,
            padded=padded,
            audit=[checks[i] for i in range(16)],
            board_before=board,
            board_after=last,
            teacher_seconds=stop - since,
            cost=resources(start),
        )
        assert not result["cost"]["swap"] and result["cost"]["allocated"] < 18 * 2**30
        write(REPORT, result)
        print(sha(REPORT), result["teacher_seconds"], result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
