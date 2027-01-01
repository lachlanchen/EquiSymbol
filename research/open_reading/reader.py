"""Full-depth span training. Every label names a cut in a visual field."""

import sys
from time import perf_counter

import numpy as np
from safetensors.torch import save, load
import torch
from torch import nn

from equisymbol.phrase_reader import Reader, SPECIAL
from equisymbol.phrase_runs import WIDTH
from research.reading_transfer.batches import transfer
from research.visual_phrases import (
    initialize as pretrained,
    learning as opt,
    prepare as upstream,
)
from research.printed_lines.learning import code

from . import study as s, course
from .study import c

STEPS = 4
WEIGHTS = "reader.safetensors"
HISTORY = "updates.jsonl.gz"
SOURCES = [
    "research/visual_phrases/initialize.py",
    "research/visual_phrases/learning.py",
    "research/visual_phrases/prepare.py",
    "equisymbol/phrase_reader.py",
    "research/reading_transfer/interaction.py",
    "research/reading_transfer/batches.py",
    "radial/stream_image_pointer.py",
    "radial/stream_selection_input.py",
    "research/printed_lines/learning.py",
]


def deep(count):
    net = Reader(count)
    net.layers.extend([type(net.layers[0])() for _ in range(6)])
    return net


@torch.no_grad()
def initialize(keys):
    torch.manual_seed(s.SEED + 4)
    src = torch.load(
        upstream.assets() / "pytorch_model.bin", weights_only=True, map_location="cpu"
    )
    assert sum(x.numel() for x in src.values()) == 117653760 and len(src) == 199
    assert list(keys[:SPECIAL]) == [0, 1, 2, 3, 6] and len(set(keys)) == len(keys)
    words = src["embeddings.word_embeddings.weight"][keys, :].contiguous()
    net = Reader(len(keys), twelve=True)
    pretrained.copy_layers(net, src)
    del src
    full = nn.ModuleList(
        node for pair in zip(net.layers, net.extra, strict=True) for node in pair
    )
    net.layers = full
    net.extra = nn.ModuleList()
    torch.set_float32_matmul_precision("highest")
    centers, assign, curve = pretrained.quantize(words[SPECIAL:].cuda())
    torch.set_float32_matmul_precision("high")
    net.book.codes[SPECIAL:] = assign.cpu()
    net.book.centers.copy_(centers.cpu())
    net.book.special.copy_(words[:SPECIAL])
    approx = net.book(torch.arange(len(keys)))
    assert torch.equal(approx[:SPECIAL], words[:SPECIAL])
    similarity = nn.functional.cosine_similarity(words[SPECIAL:], approx[SPECIAL:])
    assert torch.isfinite(similarity).all()
    return net.cuda(), dict(
        curve=curve,
        similarity=float(similarity.mean()),
        components=len(net.layers),
        source=upstream.MODEL,
        revision=upstream.REVISION,
        files=upstream.ASSETS,
    )


def schedules(rows, pairs, lengths):
    """Triplicate only training indexes. Preserve every question pair."""
    copies = [rows] + [rows[rows["lang"] == 1]] * 2
    n = len(rows)
    first = len(rows) - len(copies[1])
    assert np.all(rows["lang"][:first] == 0) and np.all(rows["lang"][first:] == 1)
    assert np.all((pairs[:, 0] >= first) == (pairs[:, 1] >= first))
    more = pairs[pairs[:, 0] >= first].astype(np.int64) - first
    mates = np.concatenate([pairs, more + n, more + n + len(copies[1])])
    mapped = np.concatenate([np.arange(n), np.arange(first, n), np.arange(first, n)])
    flat = np.concatenate(copies)
    seq = [
        opt.schedule(flat, mates, lengths[mapped], s.SEED + epoch)
        for epoch in range(STEPS)
    ]
    return mapped, seq


class Lessons:
    def __init__(self, doc):
        def read(k):
            return s.file(doc, k)

        rows = np.fromfile(read("entries"), dtype=course.INDEX)
        pairs = np.fromfile(read("mates"), "<u4").reshape(-1, 2)
        length = np.fromfile(read("length"), "<u2")
        mapped, sections = schedules(rows, pairs, length)
        assert len(set(map(len, sections))) == 1
        self.device = torch.device("cuda")
        self.plan = [pack for epoch in sections for pack in epoch]
        self.steps = len(sections[0])
        self.description = dict(
            questions=len(mapped),
            updates=len(self.plan),
            steps=self.steps,
            signatures=[opt.signature(block) for block in sections],
            pairs=sum(b.pairs for b in sections[0]),
            order_offset=opt.ORDER + s.SEED,
            run_limit=opt.RUN_LIMIT,
        )
        n = doc["coverage"]["cells"]

        def send(k, dtype, shape):
            return transfer(read(k), dtype, shape, self.device)

        self.ink = send("shape", "<i2", (n,))
        self.marks = send("owners", "<i2", (n,))
        self.layout = send("geometry", "u1", (n, 18))
        self.optics = send("features", "<f4", (-1, 384))
        self.words = send("runs", "<i2", (len(rows), WIDTH))
        self.gold = send("gold", "<i4", (-1,))
        self.address = torch.arange(960, device=self.device)
        self.labels = torch.arange(int(rows["count"].max()), device=self.device)
        self.rows = torch.from_numpy(
            rows[mapped].view("<u4").reshape(-1, 6).astype(np.int64)
        ).to(self.device)
        self.words = self.words.index_select(
            0, torch.from_numpy(mapped).long().to(self.device)
        )
        assert (
            int(self.words.min()) >= 0
            and int(self.words.max()) < doc["lexicon"]["size"]
        )

    __getitem__ = opt.Course.__getitem__


def compare_reload(net, restored, field):
    """Keep the original GPU comparison and check every weight on one CPU.

    Repeated evaluations on the same device with the same instance measure
    variation unrelated to serialization. Use one host thread and FP32 to
    make the serialization comparison independent of atomic accumulation.
    """
    assert code(restored) == code(net)
    assert all(torch.isfinite(t).all() for t in restored.state_dict().values())
    assert torch.get_num_threads() == 1

    @torch.inference_mode()
    def delta(a, b):
        valid = torch.isfinite(a)
        assert torch.equal(valid, torch.isfinite(b))
        return dict(
            max=float((a[valid] - b[valid]).abs().max()),
            changed=int((a.argmax(-1) != b.argmax(-1)).sum()),
        )

    with torch.inference_mode():
        net.eval()
        restored.cuda().eval()
        a = net(field)
        repeat = delta(a, net(field))
        gpu = delta(a, restored(field))
        assert gpu["changed"] == 0, gpu
        torch.set_float32_matmul_precision("highest")
        cpu = type(field)(*(x.cpu() for x in field))
        first = net.cpu()(cpu)
        second = restored.cpu()(cpu)
        fixed = delta(first, second)
        assert fixed["max"] < 1e-4 and fixed["changed"] == 0, fixed
        assert torch.equal(first, second)
    print("checked", repeat, gpu, fixed, flush=True)
    return dict(
        rows=len(a), max=fixed["max"], cpu_bitwise=True, gpu=gpu, same_network=repeat
    )


def reload(net, raw, batch):
    restored = deep(len(net.book.codes))
    restored.load_state_dict(load(raw), strict=True)
    return compare_reload(net, restored, batch[0])


def main(pin):
    t, b = s.begin(
        "reader",
        s.R / "reader.py",
        s.R / "course.py",
        *SOURCES,
        c.check(s.path("course"), pin),
        gpu=True,
    )
    board = s.energy.energy()
    doc = s.read("course", pin)
    lexicon = c.read(s.file(doc, course.TRIE))
    net, source = initialize(lexicon["lookup"])
    inv = net.inventory()
    initial = code(net)
    print("initialized", inv, source["similarity"], flush=True)
    trials = Lessons(doc)
    print(trials.description, flush=True)
    adam = opt.optimizer(net)
    torch.manual_seed(s.SEED + 5)
    count = len(trials.plan)
    delta = perf_counter()
    block = torch.zeros(len(opt.FIELDS), device="cuda", dtype=torch.float64)
    outputs = []
    epochs = []
    for i in range(count):
        row = opt.train(net, adam, trials[i], i + 1, count, 0.0)
        block.add_(row)
        if (i + 1) % 512 == 0 or (i + 1) % trials.steps == 0:
            values = block.cpu()
            stop = (i + 1) % trials.steps or trials.steps
            report = opt.totals(values, stop)
            outputs.append(
                dict(
                    step=i + 1,
                    from_epoch_start=report,
                    training_s=perf_counter() - delta,
                )
            )
            print(
                "reader",
                i + 1,
                count,
                round(report["located"] / report["questions"], 4),
                round(report["loss"], 5),
                round(perf_counter() - delta, 2),
                flush=True,
            )
            if stop == trials.steps:
                assert (
                    report["questions"] == trials.description["questions"]
                    and report["pairs"] == trials.description["pairs"]
                )
                epochs.append(report)
                block.zero_()
    assert len(epochs) == STEPS and code(net) != initial
    raw = save(
        {
            name: value.detach().cpu().contiguous()
            for name, value in net.state_dict().items()
        }
    )
    files = {
        WEIGHTS: c.install(s.W / WEIGHTS, lambda f: f.write(raw)),
        HISTORY: c.rows(s.W / HISTORY, outputs),
    }
    replay = reload(net, s.file(dict(files=files), WEIGHTS).read_bytes(), trials[0])
    s.finish(
        "reader",
        t,
        b,
        board=board,
        course=pin,
        reservation=doc["reservation"],
        files=files,
        inventory=inv,
        initial=initial,
        source=source,
        terminal=code(net),
        schedule=trials.description,
        epochs=epochs,
        reload=replay,
        seed_init=s.SEED + 4,
        seed_fit=s.SEED + 5,
        optimizer=dict(batch=opt.BATCH, base=opt.TUNE, added=opt.NEW, pair=opt.PAIR),
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
