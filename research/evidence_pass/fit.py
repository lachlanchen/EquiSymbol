"""Learn one small branch without touching the proposed cut."""

import sys
from time import perf_counter

import torch
from safetensors.torch import load_file, save, load
import numpy as np

from equisymbol.evidence_pass.model import Support, objective
from equisymbol.phrase_runs import WIDTH
from research.reading_transfer.batches import transfer
from research.visual_phrases import learning as opt
from research.open_reading import reader, course as original
from research.printed_lines.learning import code
from . import study as s, course
from .study import c, old

STEPS = 3
HISTORY = "history.jsonl.gz"
WEIGHTS = "support.safetensors"
BIND = [
    s.R / "fit.py",
    s.R / "course.py",
    s.E / "model.py",
    old.R / "reader.py",
    *reader.SOURCES,
]


def restore():
    dic, base, trained, release = course.lexicon()
    net = reader.deep(len(dic["keys"]))
    net.load_state_dict(load_file(old.file(trained, reader.WEIGHTS)), strict=True)
    net.requires_grad_(False).eval()
    assert code(net) == trained["terminal"]
    return net, base, trained, release


def branch(doc):
    model = Support().eval().requires_grad_(False)
    model.load_state_dict(load_file(s.file(doc, WEIGHTS)), strict=True)
    assert code(model) == doc["terminal"]
    return model


class Lessons:
    def __init__(self, doc, base):
        def read(k):
            return old.file(base, k) if k == "features" else s.file(doc, k)

        rows = np.fromfile(read("entries"), dtype=original.INDEX)
        pairs = np.fromfile(read("mates"), "<u4").reshape(-1, 2)
        length = np.fromfile(read("length"), "<u2")
        truth = np.fromfile(read("gold"), "<i4")
        assert (
            np.all(truth[pairs] == [1, 0])
            and np.array_equal(rows["address"], np.arange(len(rows)))
            and (rows["count"] == 1).all()
        )
        sections = [opt.schedule(rows, pairs, length, s.SEED + i) for i in range(STEPS)]
        assert len(set(map(len, sections))) == 1
        self.device = torch.device("cuda")
        self.plan = [pack for epoch in sections for pack in epoch]
        self.steps = len(sections[0])
        self.description = dict(
            questions=len(rows),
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
            rows.view("<u4").reshape(-1, 6).astype(np.int64)
        ).to(self.device)
        assert (
            int(self.words.min()) >= 0
            and int(self.words.max()) < doc["lexicon"]["size"]
        )

    __getitem__ = opt.Course.__getitem__


def update(net, support, batch, step, total, optimizer):
    field, y, n = batch
    truth = y[:, 0]
    optimizer.zero_grad(set_to_none=True)
    lr = 3e-4 * opt.rate(step, total)
    optimizer.param_groups[0]["lr"] = lr
    with torch.autocast("cuda", dtype=torch.bfloat16):
        t = support(net, field)
    loss, binary, order, hits = objective(t, truth, n)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(support.parameters(), 1.0)
    torch._assert_async(torch.isfinite(norm) & torch.isfinite(loss), "Nonfinite update")
    optimizer.step()
    with torch.no_grad():
        numbers = t.new_tensor([len(t), n])
        yes = truth == 1
        pred = t > 0
        return (
            torch.stack(
                (
                    numbers[0],
                    numbers[1],
                    yes.sum(),
                    (yes & pred).sum(),
                    (~yes & ~pred).sum(),
                    hits,
                    binary * len(t),
                    order,
                    loss,
                    norm,
                )
            )
            .detach()
            .double()
        )


def totals(block, i):
    n, k, pos, p, n0, h, b, r, z, g = block.tolist()
    return dict(
        questions=int(n),
        positive=int(pos),
        pairs=int(k),
        accepted=p / max(1, pos),
        declined=n0 / max(1, n - pos),
        ordered=h / max(1, k),
        nats=b / n,
        pair_nats=r / max(1, k),
        loss=z / i,
        gradient=g / i,
    )


@torch.no_grad()
def check(model, net, plate, blob):
    copy = Support().cuda().eval()
    copy.load_state_dict(load(blob), strict=True)
    one = model.eval()(net, plate)
    two = copy(net, plate)
    assert code(model) == code(copy) and torch.isfinite(one).all()
    delta = float((one - two).abs().max())
    assert delta <= 0.0001
    return dict(logits=len(one), error=delta)


def main(pin):
    t, b = s.begin("fit", *BIND, c.check(s.path("course"), pin), gpu=True)
    board = s.energy.energy()
    doc = s.read("course", pin)
    net, base, trained, release = restore()
    assert doc["inherited_features"] == base["files"]["features"]
    net = net.cuda()
    torch.manual_seed(s.SEED)
    support = Support().train().cuda()
    initial = code(support)
    adam = torch.optim.AdamW(
        support.parameters(), lr=3e-4, weight_decay=0.01, fused=True
    )
    course_data = Lessons(doc, base)
    count = len(course_data.plan)
    size = sum(p.numel() for p in support.parameters())
    assert size == 4 * 32 * (1536 + 768 + 1920 + 1920) + 385
    print(size, course_data.description, flush=True)
    clock = perf_counter()
    progress, epochs = [], []
    block = torch.zeros(10, dtype=torch.float64, device="cuda")
    for i in range(count):
        step = i + 1
        block.add_(update(net, support, course_data[i], step, count, adam))
        if step % 512 == 0 or step % course_data.steps == 0:
            m = step % course_data.steps or course_data.steps
            report = totals(block.cpu(), m)
            progress.append(
                dict(step=step, metrics=report, seconds=perf_counter() - clock)
            )
            print(
                "learn",
                step,
                count,
                round(report["nats"], 5),
                round(report["ordered"], 4),
                round(perf_counter() - clock, 2),
                flush=True,
            )
            if m == course_data.steps:
                epochs.append(report)
                assert (
                    report["questions"] == doc["coverage"]["questions"]
                    and report["pairs"] == doc["coverage"]["pairs"]
                )
                block.zero_()
    assert (
        code(net) == trained["terminal"]
        and len(epochs) == STEPS
        and initial != code(support)
    )
    blob = save(
        {k: v.detach().cpu().contiguous() for k, v in support.state_dict().items()}
    )
    replay = check(support, net, course_data[0][0], blob)
    files = {
        WEIGHTS: c.install(s.W / WEIGHTS, lambda f: f.write(blob)),
        HISTORY: c.rows(s.W / HISTORY, progress),
    }
    assert code(branch(dict(files=files, terminal=code(support)))) == code(support)
    s.finish(
        "fit",
        t,
        b,
        board=board,
        course=pin,
        files=files,
        reservation=doc["reservation"],
        parent=release["reader"],
        frozen=trained["terminal"],
        seed=s.SEED,
        torch=str(torch.__version__),
        initial=initial,
        terminal=code(support),
        trained=size,
        schedule=course_data.description,
        epochs=epochs,
        reload=replay,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
