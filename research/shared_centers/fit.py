"""Hold the reader's minibatches, loss, initialization outside the book and optimization fixed."""

import sys
from time import perf_counter

from safetensors.torch import load, save
import torch
from torch import nn

from research.open_reading import reader as p, study as base, course
from research.printed_lines.learning import code
from research.visual_phrases import learning as opt

from . import study as s
from .study import c

ARMS = ("shared", "dense", "blind")
START = "initial.safetensors"
AMEND = "d0f772bdcd7b8b0d44d8a3302e222ebeb27dd871692ba7b4df18c39d9716fe42"
SOURCE = [s.R / "fit.py", base.R / "reader.py", base.R / "course.py", *p.SOURCES]


class Separate(nn.Embedding):
    """Ordinary independent vectors. No address table is stored."""

    def __init__(self, weights):
        super().__init__(*weights.shape, _weight=weights.clone())
        self.register_buffer(
            "codes", torch.empty((len(weights), 0), dtype=torch.uint8), persistent=False
        )


def blank(mode, n):
    model = p.deep(n)
    if mode == "dense":
        model.book = Separate(torch.zeros((n, 384)))
    else:
        assert mode in ("shared", "blind")
    return model


@torch.no_grad()
def dense(net, keys):
    old = net.book
    state = torch.load(
        p.upstream.assets() / "pytorch_model.bin", weights_only=True, map_location="cpu"
    )
    raw = state["embeddings.word_embeddings.weight"][keys, :]
    assert tuple(raw.shape) == (len(keys), 384)
    assert torch.equal(raw[: p.SPECIAL], old.special.cpu())
    net.book = Separate(raw).cuda()
    assert torch.equal(net.book.weight.cpu(), raw)


def state(model):
    return {
        name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
    }


def inventory(model):
    data = model.inventory()
    params = data["floating"]
    codes = data["assignments"]
    raw = sum(v.numel() * v.element_size() for v in model.state_dict().values())
    assert raw == 4 * params + codes
    return dict(**data, uncompressed=raw, fixed_bytes=2 * params + codes)


def reload(mode, n, model, raw, batch):
    twin = blank(mode, n)
    twin.load_state_dict(load(raw), strict=True)
    return p.compare_reload(model, twin, batch[0])


def main(mode, plan, reference, matched=None):
    assert mode in ARMS and plan == s.PLAN
    extra = []
    if mode != "shared":
        assert matched
        extra.append(c.check(s.path("shared"), matched))
    t, b = s.begin(
        mode,
        *SOURCE,
        *extra,
        c.check(s.A / "start.md", AMEND),
        c.check(base.path("reader"), reference),
        gpu=True,
    )
    board = s.energy.energy()
    parent = base.read("reader", reference)
    course_info = base.read("course", parent["course"])
    lex = c.read(base.file(course_info, course.TRIE))
    keys = lex["lookup"]
    assert len(keys) == 32768
    archived = {}
    if mode == "shared":
        assert not matched
        net, source = p.initialize(keys)
        assert parent["source"]["files"] == source["files"]
        raw_start = save(state(net))
        archived[START] = c.install(s.W / START, lambda f: f.write(raw_start))
        del raw_start
    else:
        saved = s.read("shared", matched)
        assert saved["parent"] == reference
        net = blank("shared", len(keys))
        net.load_state_dict(load(s.file(saved, START).read_bytes()), strict=True)
        net.cuda()
        assert code(net) == saved["initial"]
    base_inventory = inventory(net)
    common = code(net)
    if mode == "dense":
        dense(net, keys)
    initial = code(net)
    inv = inventory(net)
    trials = p.Lessons(course_info)
    if mode == "blind":
        trials.optics.zero_()
        assert not torch.any(trials.optics) and initial == common
    assert trials.description == parent["schedule"]
    assert parent["optimizer"] == dict(
        batch=opt.BATCH, base=opt.TUNE, added=opt.NEW, pair=opt.PAIR
    )
    print(mode, inv["fixed_bytes"], inv["floating"], flush=True)
    adam = opt.optimizer(net)
    torch.manual_seed(parent["seed_fit"])
    count = len(trials.plan)
    stats = torch.zeros(len(opt.FIELDS), device="cuda", dtype=torch.float64)
    epochs = []
    trajectory = []
    start = perf_counter()
    for i in range(count):
        batch = trials[i]
        if mode == "blind":
            torch._assert_async(
                ~batch[0].optics.bool().any(), "Nonzero optical feature"
            )
        values = opt.train(net, adam, batch, i + 1, count, 0.0)
        stats.add_(values)
        if (i + 1) % 512 == 0 or (i + 1) % trials.steps == 0:
            step = (i + 1) % trials.steps or trials.steps
            record = opt.totals(stats.cpu(), step)
            duration = perf_counter() - start
            trajectory.append(
                dict(step=i + 1, from_epoch_start=record, training_s=duration)
            )
            print(
                mode,
                i + 1,
                count,
                round(record["located"] / record["questions"], 4),
                round(record["loss"], 5),
                round(duration, 2),
                flush=True,
            )
            if step == trials.steps:
                assert all(
                    record[k] == trials.description[k] for k in ("pairs", "questions")
                )
                epochs.append(record)
                stats.zero_()
    assert len(epochs) == len(parent["epochs"]) == 4 and initial != code(net)
    raw = save(state(net))
    weights = mode + ".safetensors"
    trace = mode + ".jsonl.gz"
    files = {
        **archived,
        weights: c.install(s.W / weights, lambda stream: stream.write(raw)),
        trace: c.rows(s.W / trace, trajectory),
    }
    replay = reload(
        mode,
        len(keys),
        net,
        c.check(s.W / weights, files[weights]).read_bytes(),
        trials[0],
    )
    s.finish(
        mode,
        t,
        b,
        board=board,
        parent=reference,
        course=parent["course"],
        files=files,
        weights=weights,
        bytes=len(raw),
        inventory=inv,
        base_inventory=base_inventory,
        initial=initial,
        terminal=code(net),
        steps=count,
        schedule=trials.description,
        epochs=epochs,
        training_s=trajectory[-1]["training_s"],
        torch=str(torch.__version__),
        reload=replay,
        source_files=parent["source"]["files"],
        start=common,
        replicate=matched,
        start_matches_original=common == parent["initial"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
