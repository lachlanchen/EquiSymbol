"""Training-only visual projections. The frozen prefix contains no generated answer."""

from __future__ import annotations
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

from safetensors.torch import save_file, load_file
import torch

from equisymbol import visual_trace as t
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.printed_questions import emit, prepare as prep
from research.document_reading import larger
from . import population as p, sources

SOURCE = "47713246e76d66cfe3f7236dd9dfa2f609a25e730669bcc052071c2c0ec33888"
METHOD = "4965780d401a468251ea0d2422e226e8394ef2095285cdf3bb65f254ff563a53"
FOLDER = Path.home() / ".cache" / "equisymbol" / "visual-localization"
TRIAL = p.PUB / "prefix.json"
RELEASE = p.PUB / "projection.json"
N = 2048
C = 28 * 16 * t.CHANNELS
CODE = (
    "research/visual_localization/collect.py",
    "research/visual_localization/sources.py",
    "research/visual_localization/population.py",
    "equisymbol/visual_trace.py",
    "research/printed_questions/emit.py",
    "research/stream_runtime.py",
    "research/stream_exam_kit.py",
    "research/stream_foreign_features.py",
    "research/train_stream_corpus.py",
    "research/glyph_law/inputs.py",
    "research/document_reading/larger.py",
)


def prefix(method, source):
    if (
        not __debug__
        or method != METHOD
        or p.sha(p.PUB / "method.md") != method
        or source != SOURCE
    ):
        raise ValueError("Changed feature plan")
    if p.sha(sources.INDEX) != source:
        raise ValueError("Unknown addresses")
    from transformers.models.qwen3_vl import modeling_qwen3_vl as mm

    b = larger.identity(p.PINS["validation"])
    return dict(
        method=method,
        source=source,
        backbone=b,
        weights=b["model"],
        implementation=p.sha(mm.__file__),
        torch=torch.__version__,
        channels=C,
        hidden=N,
        batch=t.BATCH,
        order=list(t.MODES),
        code={k: p.sha(k) for k in CODE},
    )


def restore(binding, device):
    if p.sha(prep.release.ROOT / "model.safetensors") != binding["weights"]:
        raise ValueError("Base model checksum")
    proc = prep.processor()
    model, info = emit.restore(proc, device)
    c = model.config.text_config
    assert info["sha256"] == binding["weights"] and (
        c.hidden_size,
        c.num_hidden_layers,
        c.num_attention_heads,
    ) == (N, 28, 16)
    return proc, t.Vision(model.model), info


def tiles(examples):
    """(page,row within page) and (query,word) indices stay in stored order."""
    totals = sources.size(examples)
    return dict(
        words=(totals["words"], N),
        attention=(totals["pairs"], 2, C),
        summary=(totals["paired_queries"], 2, N),
    )


def allocate(training):
    return {
        k: torch.empty(d, dtype=torch.uint8, device="cpu")
        for k, d in tiles(training).items()
    }


def inputs(proc, raw, requests):
    im = t.picture(raw)
    part = t.prepare_page(proc, im)
    questions = []
    stamps = []
    for content in requests:
        img = t.typeset(content)
        a, b = (t.prepare_question(proc, q) for q in (content, img))
        questions.extend([a, b])
        stamps.append(
            (
                sha256(content.encode()).hexdigest(),
                sha256(img).hexdigest(),
                a.length,
                b.length,
            )
        )
    return im, part, questions, stamps


def prepare(model, proc, raw, boxes, size, requests):
    im, page, parts, stamps = inputs(proc, raw, requests)
    if list(size) != [im.height, im.width]:
        raise ValueError("Original box geometry changed")
    frame = model.encode(page, boxes, size)
    return frame, parts, stamps


def fields(model, page, parts, *, batch):
    """Interleave typed and image suffixes. Return in input order."""
    calls = [
        model.query(page, parts[k : k + batch]) for k in range(0, len(parts), batch)
    ]
    x = torch.cat([z.attention for z in calls])
    y = torch.cat([z.summary for z in calls])
    z = page.words
    assert (
        x.shape == (len(parts), len(z), C)
        and y.shape == (len(parts), N)
        and z.shape == (len(z), N)
    )
    if any(not torch.isfinite(t.unpack(f)).all().item() for f in (z, y)):
        raise FloatingPointError("Invalid states")
    return t.Answers(x, y)


def pack_page(state, at, words, answers):
    count, n, d = answers.attention.shape
    q = count // 2
    if n != len(words) or count != 2 * q:
        raise ValueError("Incorrect format pair")
    for k, x in (
        ("words", words),
        (
            "attention",
            answers.attention.view(q, 2, n, d).transpose(1, 2).reshape(q * n, 2, d),
        ),
        ("summary", answers.summary.view(q, 2, -1)),
    ):
        assert x.dtype == torch.uint8
        state[k][at[k] : at[k] + len(x)].copy_(x)
        at[k] += len(x)


def diff(measured, control):
    a = (measured.attention.float() - control.attention.float()).abs().flatten(1)
    u, v = t.unpack(measured.summary), t.unpack(control.summary)
    angles = torch.nn.functional.cosine_similarity(u, v, dim=-1)
    return dict(
        mae=a.mean().item(),
        max_mean=a.mean(1).max().item(),
        maximum=a.amax().item(),
        fraction=(a > 0).float().mean().item(),
        cosine=angles.mean().item(),
        minimum=angles.min().item(),
    )


def nominated(groups):
    cases = sum(groups, [])
    picks = list(cases[:4])
    for rank in (
        lambda r: len(r["boxes"]),
        lambda r: len(r["queries"]),
        lambda r: max(len(q["question"]) for q in r["queries"]),
    ):
        best = max(cases, key=rank)
        if best not in picks:
            picks.append(best)
    return sorted(picks, key=lambda r: r["index"])


def signature(page):
    return [
        x.clone() for layer in page.cache.layers for x in (layer.keys, layer.values)
    ]


def unchanged(page, snapshot):
    for x, y in zip(
        (x for layer in page.cache.layers for x in (layer.keys, layer.values)),
        snapshot,
        strict=True,
    ):
        if not torch.equal(x, y):
            raise RuntimeError("In-place mutation of shared page")


@torch.inference_mode()
def capacity(groups, index, model, proc):
    checks = []
    covered = []
    for record, raw in sources.scans(nominated(groups), index):
        t0 = perf_counter()
        requests = [q["question"] for q in record["queries"]]
        page, parts, stamps = prepare(
            model, proc, raw, record["boxes"], record["size"], requests
        )
        sig = signature(page)
        a = fields(model, page, parts, batch=t.BATCH)
        one = fields(model, page, parts, batch=1)
        full = [model.combined(page, x) for x in parts]
        direct = t.Answers(
            torch.cat([z.attention for z in full]), torch.cat([z.summary for z in full])
        )
        rev = fields(model, page, parts[::-1], batch=t.BATCH)
        reversed_result = t.Answers(rev.attention.flip(0), rev.summary.flip(0))
        unchanged(page, sig)
        compare = {
            s: diff(x, y)
            for s, x, y in (
                ("batched_vs_full", a, direct),
                ("one_vs_full", one, direct),
                ("batched_vs_one", a, one),
                ("reverse", a, reversed_result),
            )
        }
        projected = allocate([record])
        at = defaultdict(int)
        pack_page(projected, at, page.words, a)
        assert all(len(v) == at[k] for k, v in projected.items())
        checks.append(
            dict(
                index=record["index"],
                positions=page.page.length,
                words=len(page.words),
                calls=len(parts),
                comparisons=compare,
                seconds=perf_counter() - t0,
            )
        )
        covered.append((record["encoded"], stamps))
        print(
            "comparison",
            record["index"],
            page.layout,
            len(parts),
            compare["batched_vs_full"],
            flush=True,
        )
        del sig, page
    return dict(
        rows=checks,
        addresses=p.digest(covered),
        accepted=all(
            c["mae"] < 1 and c["cosine"] > 0.99
            for r in checks
            for c in r["comparisons"].values()
        ),
    )


def path(i):
    if not 0 <= i < sources.PARTS:
        raise ValueError("Block range")
    suffix = f"{i:02d}"
    return p.PUB / "features" / (suffix + ".json"), FOLDER / (suffix + ".safetensors")


def verify_trial(pin, b):
    if not pin or p.sha(TRIAL) != pin:
        raise ValueError("External feature check missing")
    trial = p.read(TRIAL)
    if trial["binding"] != b or not trial["result"]["accepted"]:
        raise ValueError("Rejected prefix")
    return trial


@torch.inference_mode()
def project(i, records, addresses, model, proc, start):
    file = path(i)[1]
    file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if file.exists():
        raise FileExistsError(file)
    if shutil.disk_usage(file.parent).free < 12 * (2**30):
        raise RuntimeError("No room")
    table = allocate(records)
    seen = []
    at = defaultdict(int)
    total_words = queries = slots = steps = 0
    for row, raw in sources.scans(records, addresses):
        checks = row["queries"]
        page, parts, stamps = prepare(
            model, proc, raw, row["boxes"], row["size"], [q["question"] for q in checks]
        )
        out = fields(model, page, parts, batch=t.BATCH)
        pack_page(table, at, page.words, out)
        seen.append(
            [
                row["index"],
                row["encoded"],
                [q["id"] for q in checks],
                stamps,
                page.layout,
            ]
        )
        total_words += len(page.words)
        queries += len(checks)
        slots += page.page.length
        steps += sum(x.length for x in parts)
        del out, page, parts
        if len(seen) % 25 == 0:
            c = resources(start)
            print(
                "project",
                i,
                len(seen),
                len(records),
                queries,
                total_words,
                round(c["wall_seconds"], 2),
                c["allocated"],
                flush=True,
            )
            ensure(c)
    assert len(seen) == len(records) and all(len(v) == at[k] for k, v in table.items())
    assert total_words == len(table["words"]) and queries == len(table["summary"])
    tmp = file.with_suffix(".writing")
    save_file(table, tmp)
    os.replace(tmp, file)
    stamp = p.sha(file)
    verify_table(file, table)
    return dict(
        part=i,
        sizes=sources.size(records),
        sha256=stamp,
        bytes=file.stat().st_size,
        addresses=p.digest(seen),
        prefix=slots,
        suffix=steps,
        projections=2 * queries,
    )


def verify_table(file, table):
    stored = load_file(file)
    if stored.keys() != table.keys() or any(
        not torch.equal(v, stored[k]) for k, v in table.items()
    ):
        raise ValueError("Feature readback")


def ensure(cost):
    if (
        cost["allocated"] > 19 * 2**30
        or cost["swap"]
        or cost["cgroup_peak"] > 20 * 2**30
        or cost["wall_seconds"] > 5400
    ):
        raise RuntimeError("Feature budget exceeded", cost)


def load_projection(pin, authenticate=False):
    if not pin or p.sha(RELEASE) != pin:
        raise ValueError("External projection digest missing")
    saved = p.read(RELEASE)
    check_projection(saved["parts"], authenticate, saved["binding"], saved["trial"])
    return saved


def check_projection(pins, authenticate, b, trial):
    if len(pins) != sources.PARTS or b != prefix(METHOD, SOURCE):
        raise ValueError("Changed projection inputs")
    verify_trial(trial, b)
    rows = []
    for i, pin in enumerate(pins):
        public, f = path(i)
        if p.sha(public) != pin:
            raise ValueError("Unverified part")
        doc = p.read(public)
        r = doc["result"]
        if (
            doc["binding"] != b
            or r["part"] != i
            or doc["trial"] != trial
            or r["sizes"] != p.read(sources.INDEX)["sizes"][i]
            or f.stat().st_size != r["bytes"]
            or authenticate
            and p.sha(f) != r["sha256"]
        ):
            raise ValueError("Feature identity changed")
        ensure(doc["cost"])
        rows.append(doc)
    return dict(
        pages=sum(r["result"]["sizes"]["pages"] for r in rows),
        queries=sum(r["result"]["projections"] // 2 for r in rows),
        boxes=sum(r["result"]["sizes"]["words"] for r in rows),
        interactions=sum(r["result"]["sizes"]["pairs"] for r in rows),
        prefix=sum(r["result"]["prefix"] for r in rows),
        suffix=sum(r["result"]["suffix"] for r in rows),
        seconds=sum(r["cost"]["wall_seconds"] for r in rows),
        bytes=sum(r["result"]["bytes"] for r in rows),
        allocated=max(r["cost"]["allocated"] for r in rows),
        cgroup=max(r["cost"]["cgroup_peak"] for r in rows),
    )


def seal(trial, *pins):
    started = perf_counter()
    root = p.bounds(6, False)
    b = prefix(METHOD, SOURCE)
    if RELEASE.exists():
        raise FileExistsError(RELEASE)
    summary = check_projection(pins, True, b, trial)
    assert (summary["queries"], summary["pages"], summary["interactions"]) == (
        32276,
        9191,
        6369825,
    )
    usage = p.receipt(root, started)
    if usage["seconds"] > 1500 or usage["swap_bytes"]:
        raise RuntimeError(usage)
    p.write(
        RELEASE,
        dict(binding=b, trial=trial, parts=list(pins), summary=summary, cost=usage),
    )
    print("terminal", p.sha(RELEASE), summary, flush=True)


def main(stage, *args):
    os.umask(0o077)
    start = perf_counter()
    if stage == "seal":
        return seal(*args)
    trial = None
    p.bounds(20, True)
    if stage == "trial":
        method, source = args
        out = TRIAL
    elif stage == "project":
        part, trial = args
        i = int(part)
        out, file = path(i)
        method, source = METHOD, SOURCE
        if file.exists():
            raise FileExistsError(file)
    else:
        raise ValueError("Unrecognized feature stage")
    if out.exists():
        raise FileExistsError(out)
    b = prefix(method, source)
    if trial:
        verify_trial(trial, b)
    groups, diag, address = sources.verify(source)
    del diag
    with job(0.77) as run:
        assert run.world == 1
        before = energy(run.gpus)
        proc, model, weights = restore(b, run.device)
        if stage == "trial":
            result = capacity(groups, address, model, proc)
        else:
            result = project(i, groups[i], address, model, proc, start)
        torch.cuda.synchronize()
        after = energy(run.gpus)
        cost = resources(start)
        ensure(cost)
    p.write(
        out,
        dict(
            binding=b,
            trial=trial,
            weights=weights,
            result=result,
            cost=cost,
            before=before,
            after=after,
        ),
    )
    print(
        "terminal",
        p.sha(out),
        cost,
        result.get("accepted", result.get("sizes")),
        flush=True,
    )
    if not result.get("accepted", True):
        raise RuntimeError("Preserve feature failure")


if __name__ == "__main__":
    main(*sys.argv[1:])
