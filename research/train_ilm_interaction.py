"""Train an endpoint reader with a disposable predictive head on displaced or real paired sites."""

from __future__ import annotations
from copy import deepcopy
import os
import sys
from time import perf_counter
import torch
from safetensors.torch import save_file, load_file

from radial.ilm.interaction import Interaction, difference, cosine, DECAY, EPS, MODES
from research import train_ilm_contest as old, verify_ilm_interaction as proof
from research.stream_legend import sha, read, write

PUBLIC, PRIVATE = proof.PUBLIC, proof.PRIVATE
REG = PUBLIC / "jobs.json"
CODES = (
    *old.CODES,
    "research/verify_ilm_interaction.py",
    "research/train_ilm_interaction.py",
    "radial/ilm/interaction.py",
)
PREFIX = 128
SCALE = 2.0
COLS = (
    "gradient_head",
    "auxiliary",
    "interaction_cos",
    "displaced_cos",
    "whole_cos",
    "zero_predicted",
    "zero_teacher",
)


class Aligned:
    def __init__(self, device):
        self.short = old.Inputs(device)
        self.full = old.prior.Inputs(device)
        self.bank = self.short.bank
        assert torch.equal(self.bank, self.full.bank)
        self.rows = torch.tensor([4, 5, 6, 7, 12, 13, 14, 15], device=device)
        self.clean = torch.tensor([4, 5, 12, 13], device=device)

    def forward(self, model, i, arm):
        page, target = self.short.batch(i, "two")
        orig, truth = self.full.batch(i, "repeat")
        logits, h = model.read(page, self.bank)
        loss, stats = old.risk(logits, target, "worst")
        a, b = self.rows, self.clean
        teacher = old.Page(orig.source[b], orig.layout[b], None, orig.sizes[b])
        signal = model.signals(h[a], page.sizes[a], target[a], teacher, truth[b], self.bank, mode=arm)
        return loss, stats, signal


def start_model(digest, device):
    layer = old.Reader.load("shift", digest, device=device).layer
    torch.manual_seed(old.parallel.plan.SEED)
    model = Interaction(layer).to(device).train()
    opts = tuple(old.parallel.setup(m, device) for m in (model.reader, model.project))
    assert not model.target.training and not any(p.requires_grad for p in model.target.parameters())
    return model, opts


def update(arm, model, opts, batches, i, *, cuda):
    for opt in opts:
        for group in opt.param_groups:
            group["lr"] = group["peak"] * old.lesson.step_size(i, old.plan.STEPS)
        opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
        loss, stats, signals = batches.forward(model, i, arm)
        aux = signals.loss(arm)
        total = loss + SCALE * aux
    total.backward()
    norms = torch.stack(
        [
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, foreach=True)
            for m in (model.reader, model.project)
        ]
    )
    record = torch.cat(
        (stats, norms.double(), aux.detach().double().view(1), signals.metrics().double())
    )
    torch._assert_async(torch.isfinite(record).all(), "Nonfinite update")
    for opt in opts:
        opt.step()
    model.advance()
    return record


def manifest(alignment, parent):
    a = proof.verify(alignment)
    previous = old.manifest(proof.SCHEDULE, parent)
    return dict(
        protocol=a["plan"],
        alignment=alignment,
        base=previous,
        prior_two=proof.TWO,
        code={k: sha(k) for k in CODES},
        arms=list(MODES),
        scale=SCALE,
        decay=DECAY,
        epsilon=EPS,
        sample_steps=PREFIX,
        mode="two",
        device="cuda",
        precision="bf16",
        clip_each=1.0,
    )


def overlaps(batches, verification):
    output = {}
    for lang, block in (("en", 1), ("zh", 3)):
        pairs = sites = 0
        for both in batches.full.menu[:, 0, block, :2].tolist():
            p = both[0][1]
            ends = []
            for q, n, _, code, _ in both:
                start = code // 96 - q
                ends.append(set(range(start, start + code % 96 + 1)))
                assert p == n
            total = ends[0] | ends[1]
            shared = sum(any((j + p // 2) % p in total for j in span) for span in ends)
            pairs += int(shared > 0)
            sites += shared
        assert sites == verification["pairs"][lang]["overlaps_either"]
        output[lang] = dict(sites=sites, pairs=pairs)
    return output


def register(alignment, parent):
    t = perf_counter()
    if REG.exists():
        raise ValueError("Already registered")
    c = proof.cpu()
    desc = manifest(alignment, parent)
    batches = Aligned("cpu")
    sample = overlaps(batches, read(proof.REPORT))
    model, opts = start_model(parent, "cpu")
    control = deepcopy(model.reader)
    opt = old.parallel.setup(control, "cpu")
    values = old.update("two", control, opt, batches.short, 1, cuda=False)
    torch.manual_seed(old.parallel.plan.SEED)
    replay = update("detached", model, opts, batches, 1, cuda=False)
    assert torch.equal(replay[:9], values)
    assert old.earlier.signature(control) == old.earlier.signature(model.reader)
    assert all(p.grad is None for p in model.target.parameters())
    model.eval()
    with torch.no_grad():
        for arm, i in zip(MODES, (1, 2, 3, old.plan.STEPS), strict=True):
            _, _, signal = batches.forward(model, i, arm)
            assert signal.predicted.shape == (2, 2, 2, 2, 64) and torch.isfinite(signal.loss(arm))
    write(
        REG,
        dict(
            spec=desc,
            coincidences=sample,
            detached_cpu=old.earlier.signature(control),
            first=replay.tolist(),
            cost=proof.receipt(c, t),
        ),
    )
    print("jobs", sha(REG), sample, flush=True)


def paths(arm):
    if arm not in MODES:
        raise ValueError("Unknown auxiliary objective")
    return PUBLIC / f"{arm}.json", PRIVATE / arm


def authenticate(pin, parent):
    if not __debug__ or sha(REG) != pin:
        raise ValueError("Registration changed")
    record = read(REG)["spec"]
    assert record == manifest(record["alignment"], parent)
    return record


def geometry(m):
    x = m.reshape(-1, m.shape[-1]).cpu().double()
    s = torch.linalg.svdvals(x - x.mean(dim=0))
    v = s.square()
    p = v / v.sum().clamp_min(1e-30)
    rank = float((-(p * p.clamp_min(1e-30).log()).sum()).exp()) if v.sum() > 0 else 0.0
    return dict(
        n=len(x),
        dimension=x.shape[1],
        variance=float(v.sum() / len(x)),
        mean_norm=float(x.norm(dim=1).mean()),
        zero=int((x.norm(dim=1) < EPS).sum()),
        effective_rank=rank,
        leading=float(p[0]),
    )


@torch.no_grad()
def diagnostic(model, arm, batches):
    model.eval()
    parts = [[], [], []]
    for i in range(1, PREFIX + 1):
        _, _, x = batches.forward(model, i, arm)
        for block, v in zip(parts, (x.predicted, x.original, x.displaced), strict=True):
            block.append(v)
    a, b, c = map(torch.cat, parts)
    p, q, r = map(difference, (a, b, c))
    assert torch.equal(q[:, 0], q[:, 1]) and torch.equal(r[:, 0], r[:, 1])
    return dict(
        steps=PREFIX,
        examples=PREFIX * 2,
        interaction_cos=float(cosine(p, q).mean()),
        displaced_cos=float(cosine(p, r).mean()),
        whole_cos=float(cosine(a, b).mean()),
        teacher_cos=float(cosine(q, r).mean()),
        predicted=geometry(p),
        target=geometry(q[:, 0]),
        displaced=geometry(r[:, 0]),
        predicted_sites=geometry(a),
        target_sites=geometry(b[:, 0]),
    )


def save(module, path):
    save_file(old.earlier.weights(module), str(path))
    clone = deepcopy(module).cpu()
    clone.load_state_dict(load_file(str(path)), strict=True)
    sig = old.earlier.signature(module)
    assert old.earlier.signature(clone) == sig
    return dict(
        file=str(path),
        weights=sha(path),
        final=sig,
        bytes=path.stat().st_size,
        parameters=sum(x.numel() for x in module.parameters()),
    )


def limits(start):
    cost = old.guard(start)
    if cost["allocated"] >= 18 * 2**30:
        raise RuntimeError("Activation ceiling")
    return cost


def fit(pin, parent, arm):
    t = perf_counter()
    out, root = paths(arm)
    if out.exists() or root.exists():
        raise FileExistsError("Refuse to replace a fitted reader")
    with old.job(0.64) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        entry = old.energy(owner.gpus)
        meta = authenticate(pin, parent)
        net, opts = start_model(parent, owner.device)
        initial = old.earlier.signature(net.reader)
        assert initial == old.earlier.signature(net.target)
        assert net.reader.dimensions()["total"] == meta["base"]["parameters"]
        record = dict(
            arm=arm,
            registration=pin,
            ancestor=parent,
            initial=initial,
            initial_head=old.earlier.signature(net.project),
            energy=entry,
            invocation=os.environ["INVOCATION_ID"],
            torch=str(torch.__version__),
        )
        data = Aligned(owner.device)
        root.mkdir(parents=True)
        total = old.plan.STEPS
        torch.cuda.synchronize()
        since = begin = perf_counter()
        history = []
        acc = None
        last = 0
        for i in range(1, total + 1):
            val = update(arm, net, opts, data, i, cuda=True)
            acc = val if acc is None else acc + val
            if i % 128 and i != total:
                continue
            count = i - last
            row = old.measured(acc[:9], count)
            row.update(zip(COLS, (acc[9:] / count).tolist(), strict=True))
            now = perf_counter()
            row.update(begin=last, step=i, seconds=now - since)
            cost = limits(t)
            print(
                arm,
                i,
                *[
                    round(row[k], 5)
                    for k in ("nll", "exact", "auxiliary", "interaction_cos", "displaced_cos")
                ],
                round(row["seconds"], 3),
                cost["allocated"],
                flush=True,
            )
            write(root / "progress.json", row)
            history.append(row)
            last = i
            since = now
            acc = None
        torch.cuda.synchronize()
        train_seconds = perf_counter() - begin
        end_fit = old.energy(owner.gpus)
        assert sum(row["questions"] for row in history) == meta["base"]["total"]["presentations"]
        model = save(net.reader, root / "weights.safetensors")
        head = save(net.project, root / "project.safetensors")
        teacher = save(net.target, root / "ema.safetensors")
        assert initial != model["final"] and record["initial_head"] != head["final"]
        two = read(old.PUBLIC / "two.json")
        sample = diagnostic(net, arm, data)
        assert model["final"] == old.earlier.signature(net.reader)
        write(root / "history.json", history)
        result = dict(
            **record,
            **model,
            auxiliary=head,
            ema=teacher,
            two_equal=model["final"] == two["final"],
            steps=total,
            train_seconds=train_seconds,
            train_energy_end=end_fit,
            diagnostics=sample,
            history=history,
            progress=sha(root / "history.json"),
            last_energy=old.energy(owner.gpus),
            cost=limits(t),
        )
        write(out, result)
        print("terminal", arm, sha(out), result["two_equal"], result["cost"], flush=True)


def load(arm, pin, device):
    path, root = paths(arm)
    if not __debug__ or sha(path) != pin:
        raise ValueError("Supply terminal digest")
    d = read(path)
    assert d["arm"] == arm and d["registration"] == sha(REG) and d["steps"] == old.plan.STEPS
    assert d["progress"] == sha(root / "history.json")
    for name, entry in (("weights", d), ("project", d["auxiliary"]), ("ema", d["ema"])):
        file = root / (name + ".safetensors")
        assert entry["file"] == str(file) and sha(file) == entry["weights"]
    m = old.Selector("shift")
    m.load_state_dict(load_file(d["file"]), strict=True)
    assert d["final"] == old.earlier.signature(m)
    return m.to(device).eval().requires_grad_(False)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        register(*sys.argv[1:])
    else:
        fit(*sys.argv[1:])
