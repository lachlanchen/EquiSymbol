"""Matched spatial and flat long-document training on the same frozen glyph backbone."""

from __future__ import annotations
from itertools import islice
import os
from time import perf_counter
import sys

from safetensors.torch import load_file, save_file
import torch

from equisymbol import scan_reader as m
from research.reading_transfer import train as prior, geometry as layouts
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.train_stream_glance import signature
from research.glyph_law.inputs import bounds
from . import course as c, supervision as s, archives as a


TRIAL = a.PUBLIC / "selector-trial.json"
CODE = (
    "research/document_reading/course.py",
    "research/document_reading/selector.py",
    "research/reading_transfer/learning.py",
    "research/reading_transfer/interaction.py",
    "research/reading_transfer/train.py",
    "research/reading_transfer/batches.py",
    "radial/stream_visual_quotation.py",
    "radial/stream_image_pointer.py",
    "radial/stream_visual_encoder.py",
    "equisymbol/context_reader.py",
)


def path(arm):
    if arm not in m.ARMS[:2]:
        raise ValueError("Only spatial and flat are adapted")
    return a.PUBLIC / (arm + ".json"), a.PRIVATE / (arm + ".safetensors")


def cost(start, max_time):
    r = resources(start)
    if (
        r["wall_seconds"] > max_time
        or r["allocated"] > 21 * (1 << 30)
        or r["swap"]
        or r["cgroup_peak"] > 20 * (1 << 30)
        or "4090" not in r["name"]
    ):
        raise RuntimeError("One-card training cap", r)
    return r


def binding(fields, parent, geometry):
    if not __debug__ or (sha(s.OUT), sha(prior.paths("interaction")[0]), sha(layouts.OUT)) != (
        fields,
        parent,
        geometry,
    ):
        raise ValueError("Require all three original digests")
    meta = read(s.OUT)
    old = read(prior.paths("interaction")[0])
    trial = read(prior.TRIAL)
    if (
        meta["binding"] != s.identity(meta["binding"]["alignment"])
        or old["job"]["trial"] != sha(prior.TRIAL)
        or trial["bindings"]["geometry"] != geometry
    ):
        raise ValueError("Invalid continuation")
    return dict(
        fields=fields,
        parent=parent,
        geometry=geometry,
        rule=s.RULE,
        steps=old["step"],
        initial=old["final"],
        stationary=trial["measure"]["stationary"],
        seed=s.SEED,
        torch=str(torch.__version__),
        code={k: sha(k) for k in CODE},
    )


def authenticated(pin):
    if not pin or sha(TRIAL) != pin:
        raise ValueError("Unverified trial")
    rec = read(TRIAL)
    b = rec["binding"]
    if (
        b != binding(b["fields"], b["parent"], b["geometry"])
        or not rec["reset"]
        or not rec["plan"]["steps"]
    ):
        raise ValueError("Incomplete timing admission")
    return rec


def replay(arm, pin, device):
    if arm == "original":
        # Here pin is the receipt of the trained Interaction reader.
        reader = prior.restore("interaction", pin, device)
        return m.Spatial(reader.layer, arm).to(device).eval().requires_grad_(False), reader
    header, file = path(arm)
    if not pin or sha(header) != pin:
        raise ValueError("Unverified answer model")
    r = read(header)
    test = authenticated(r["trial"])
    b = test["binding"]
    if r["steps"] != test["plan"]["steps"] or r["arm"] != arm or sha(file) != r["weights"]:
        raise ValueError("Wrong trained model")
    net, reader = replay("original", b["parent"], device)
    net.arm = arm
    net.load_state_dict(load_file(str(file)), strict=True)
    if signature(net) != r["final"] or c.broad.backbone(net.base) != b["stationary"]:
        raise ValueError("Stationary ink or backbone changed")
    return net.eval().requires_grad_(False), reader


def opening(b, device, arm):
    data = s.verify(b["fields"])
    large = layouts.verify(b["geometry"])
    source = prior.restore("interaction", b["parent"], device).layer
    if signature(source) != b["initial"] or c.broad.backbone(source) != b["stationary"]:
        raise ValueError("Wrong initial state")
    current = c.Course(device)
    other, bank = c.broad.prepare(large, device)
    if len(current.queries) != data["views"]:
        raise ValueError("Partial schedule")
    model = m.Spatial(source, arm).to(device)
    opt = c.setup(model)
    return model, opt, current, other, bank


def measure(fields, parent, geometry):
    os.umask(0o077)
    bounds(20, True)
    start = perf_counter()
    if TRIAL.exists():
        raise FileExistsError("Preserve the trial")
    b = binding(fields, parent, geometry)
    with job(0.845) as run:
        if run.world != 1:
            raise ValueError("One board")
        before = energy(run.gpus)
        net, opt, course, other, bank = opening(b, run.device, "spatial")
        init = signature(net)
        copy = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        large = max(course.orders[0], key=lambda z: z.width * z.windows)
        train = [large] + [z for i, z in islice(c.tasks(course, 1), 143)]
        if len(train) != 144:
            raise ArithmeticError("Insufficient training updates")
        steps = c.digest(c.tasks(course, 6))[0]
        times = []
        torch.cuda.synchronize()
        for j, task in enumerate(train):
            t = perf_counter()
            values, n = c.update(net, opt, task, course, other, bank, j + 1, steps)
            torch.cuda.synchronize()
            times.append(perf_counter() - t)
            if not torch.isfinite(values).all():
                raise ArithmeticError("Nonfinite timing gradients")
        plan = c.budget(times, course)
        if signature(net) == init:
            raise ArithmeticError("No measured update")
        net.load_state_dict(copy, strict=True)
        new = c.setup(net)
        if signature(net) != init or new.state:
            raise ArithmeticError("Failed reset")
        status = dict(
            binding=b,
            init=init,
            plan=plan,
            times=times,
            stress=[large.width, large.windows],
            active=sum(x.numel() for x in net.parameters() if x.requires_grad),
            parameters=net.base.size() + m.EXTRA,
            reset=True,
            after=energy(run.gpus),
            before=before,
            cost=cost(start, 2400),
        )
        write(TRIAL, status)
        print("terminal", sha(TRIAL), plan, flush=True)
        if not plan["steps"]:
            raise RuntimeError("One traversal did not fit")


def train(pin, arm):
    os.umask(0o077)
    start = perf_counter()
    bounds(20, True)
    registration = authenticated(pin)
    plan = registration["plan"]
    b = registration["binding"]
    out, file = path(arm)
    if out.exists() or file.exists():
        raise FileExistsError("Preserve the original training arm")
    with job(0.845) as run:
        if run.world != 1:
            raise ValueError("One board")
        before = energy(run.gpus)
        net, opt, course, other, bank = opening(b, run.device, arm)
        if signature(net) != registration["init"] or opt.state:
            raise ArithmeticError("Nonidentical initialization")
        j = plan["traversals"]
        if c.digest(c.tasks(course, j)) != (plan["steps"], plan["order"]):
            raise ArithmeticError("Timing vs schedule")
        n = 0
        replayed = 0
        touches = 0
        scans = 0
        length = plan["steps"]
        measures = torch.empty((length, 3), device=bank.device)
        torch.cuda.synchronize()
        begin = perf_counter()
        epochs = []
        for k, (epoch, task) in enumerate(c.tasks(course, j)):
            if epoch == len(epochs):
                epochs.append(dict(first=k + 1, updates=0, views=0, fields=0, questions=0))
            row = epochs[epoch]
            values, count = c.update(net, opt, task, course, other, bank, k + 1, length)
            measures[k] = values
            n += 1
            row["updates"] += 1
            if isinstance(task, int):
                replayed += 1
                touches += count
                row["questions"] += count
            else:
                scans += count
                row["views"] += count
                row["fields"] += task.windows
            if n % 256 == 0 or n == length:
                status = measures[max(0, n - 256) : n].mean(0)
                if not torch.isfinite(status).all():
                    raise ArithmeticError("Nonfinite optimizer update")
                print(
                    "answers",
                    arm,
                    n,
                    [round(x, 5) for x in status.tolist()],
                    round(perf_counter() - begin, 3),
                    flush=True,
                )
                cost(start, 2700)
        if (
            n != length
            or replayed != length // 5
            or scans != j * len(course.queries)
            or any(
                z["fields"] != len(course.windows) or z["views"] != len(course.queries) for z in epochs
            )
        ):
            raise ArithmeticError("Whole-interval course mismatch")
        if not torch.isfinite(measures).all() or any(not p.isfinite().all() for p in net.parameters()):
            raise ArithmeticError("Invalid model")
        for row in epochs:
            start_epoch = row["first"] - 1
            d = measures[start_epoch : start_epoch + row["updates"]]
            row.update(average=d.double().mean(0).tolist(), peak_gradient=float(d[:, 2].max()))
        if c.broad.backbone(net.base) != b["stationary"]:
            raise ArithmeticError("Gate failed")
        final = signature(net)
        if final == registration["init"] or not net.after.weight.count_nonzero():
            raise ArithmeticError("No adaptation")
        if arm == "flat" and (
            net.before.weight[:, :4].count_nonzero() or net.after.weight[:, :4].count_nonzero()
        ):
            raise ArithmeticError("Flat arm contains spatial coefficients")
        tmp = file.with_suffix(".part")
        if tmp.exists():
            raise FileExistsError(tmp)
        save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(tmp))
        restored = m.Spatial(m.ContextReader(), arm)
        restored.load_state_dict(load_file(str(tmp)))
        if signature(restored) != final:
            raise ArithmeticError("Verification failed")
        tmp.rename(file)
        record = dict(
            trial=pin,
            arm=arm,
            steps=n,
            epochs=epochs,
            queries=scans,
            windows=sum(u["fields"] for u in epochs),
            rehearsal=touches,
            rehearsal_steps=replayed,
            parameters=net.base.size() + m.EXTRA,
            order=plan["order"],
            initial=registration["init"],
            final=final,
            weights=sha(file),
            bytes=file.stat().st_size,
            after=energy(run.gpus),
            before=before,
            cost=cost(start, 2700),
        )
        write(out, record)
        print("terminal", record["weights"], sha(out), flush=True)


if __name__ == "__main__":
    {"fit": train, "trial": measure}[sys.argv[1]](*sys.argv[2:])
