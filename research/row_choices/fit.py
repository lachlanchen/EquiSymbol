"""Matched training from the same optical features, assignments and MiniLM state."""

import sys
from time import perf_counter
import torch
from safetensors.torch import save, load_file
from research.printed_lines.learning import code
from research.open_reading import course, study as old, reader as parent
from research.open_reading.reader import (
    WEIGHTS,
    HISTORY,
    STEPS,
    Lessons,
    reload,
    opt,
)
from . import study as s
from .study import c
from .loss import train
from . import initial as start


def main(pin, *, control=False):
    tag = "control" if control else "fit"
    prefix = "control." if control else ""
    output, history = prefix + WEIGHTS, prefix + HISTORY
    t, b = s.begin(
        tag,
        s.R / "fit.py",
        s.R / "control.py",
        s.R / "initial.py",
        s.path("initial"),
        c.check(s.A / "initialization.md", start.RULE),
        s.R / "loss.py",
        "tests/test_row_choices.py",
        c.check(old.path("reader"), s.FIT),
        gpu=True,
    )
    fixed = s.follow("initial", pin)
    base = old.read("reader", s.FIT)
    c.verify(base["bindings"])
    b.update(base["bindings"])
    b.update(
        c.pins(
            [
                old.R / "reader.py",
                "research/reading_transfer/interaction.py",
                "research/visual_phrases/prepare.py",
            ]
        )
    )
    assert base["seed_init"] == old.SEED + 4 and base["seed_fit"] == old.SEED + 5
    assert (
        base["optimizer"]
        == dict(batch=opt.BATCH, base=opt.TUNE, added=opt.NEW, pair=opt.PAIR)
        and opt.PAIR == 0.25
        and parent.WEIGHTS == WEIGHTS
    )
    board = old.energy.energy()
    doc = old.read("course", base["course"])
    lexicon = c.read(old.file(doc, course.TRIE))
    net = parent.deep(len(lexicon["keys"]))
    net.load_state_dict(load_file(s.file(fixed, start.FILE)), strict=True)
    net.cuda().train()
    source = fixed["source"]
    inv = net.inventory()
    initial = code(net)
    print("initialized", inv, source["similarity"], flush=True)
    trials = Lessons(doc)
    print(trials.description, flush=True)
    assert initial == fixed["initial"] and inv == base["inventory"]
    assert trials.description == base["schedule"] and STEPS == 4
    run = opt.train if control else train
    adam = opt.optimizer(net)
    torch.manual_seed(old.SEED + 5)
    count = len(trials.plan)
    delta = perf_counter()
    block = torch.zeros(len(opt.FIELDS), device="cuda", dtype=torch.float64)
    outputs = []
    epochs = []
    for i in range(count):
        row = run(net, adam, trials[i], i + 1, count, 0.0)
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
        output: c.install(s.W / output, lambda f: f.write(raw)),
        history: c.rows(s.W / history, outputs),
    }
    replay = reload(net, s.file(dict(files=files), output).read_bytes(), trials[0])
    assert c.digest(net.book.codes.cpu().numpy().tobytes()) == fixed["codes"]
    s.finish(
        tag,
        t,
        b,
        board=board,
        parent=s.FIT,
        start=pin,
        weights=output,
        codes=fixed["codes"],
        course=base["course"],
        reservation=doc["reservation"],
        files=files,
        inventory=inv,
        initial=initial,
        source=source,
        terminal=code(net),
        schedule=trials.description,
        epochs=epochs,
        reload=replay,
        seed_init=old.SEED + 4,
        seed_fit=old.SEED + 5,
        optimizer=dict(batch=opt.BATCH, base=opt.TUNE, added=opt.NEW, pair=opt.PAIR),
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
