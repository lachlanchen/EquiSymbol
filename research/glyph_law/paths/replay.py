"""Recompute every conditional leaf in the first actual page batches. No targets."""

from collections import Counter
import sys
from time import perf_counter

from safetensors.torch import load_file
import torch

from research.glyph_law.paths import emit as e
from research.glyph_law.paths.emit import paths, old, write, sha
from research.stream_exam_kit import load_rows

DEST = e.PUBLIC / "replay.json"


def same_events(one, two):
    def view(r):
        return (
            r["format"],
            r["page"],
            r["answer"],
            r["stop"],
            r["png"],
            [(x["verb"], x.get("begin"), x.get("end"), x["width"], x["offset"]) for x in r["trace"]],
        )

    return view(one) == view(two)


class Audit:
    def __init__(self):
        self.values = None

    def __call__(self, head, vectors, root, proj, selected, logp):
        # Compute the complete support in physical bank order using a rectangular matrix.
        # Orders involve the native (binary32) unnormalized root and within-group log probability.
        # Costs use a second normalization in binary64.
        k = selected.shape[1]
        indices = torch.arange(head.groups, device=root.device)
        full = head.inside(proj[:, None, :], indices)
        rank = torch.cat((root[:, :256], (root[:, 256:, None] + full.log_softmax(-1)).flatten(1)), 1)[
            :, : head.total
        ]
        coarse = root.double().log_softmax(-1)
        score = torch.cat(
            (coarse[:, :256], (coarse[:, 256:, None] + full.double().log_softmax(-1)).flatten(1)), 1
        )[:, : head.total]
        predicted = rank.argsort(dim=-1, descending=True, stable=True)[:, :k]
        gap = (rank.gather(1, predicted) - rank.gather(1, selected)).abs().max()
        deviation = (score.gather(1, selected) - logp).abs().max()
        norm = score.exp().sum(-1).sub(1.0).abs().max()
        changed = selected != predicted
        count = torch.tensor([len(root)], device=root.device)
        totals = torch.stack((count[0], changed.any(1).sum(), changed.sum()))
        maxima = torch.stack((gap.double(), deviation, norm))
        if self.values is None:
            self.values = totals, maxima
        else:
            self.values = (self.values[0] + totals, torch.maximum(self.values[1], maxima))

    def info(self):
        totals, worst = self.values
        n, rows, choices = totals.tolist()
        gap, delta, normal = worst.tolist()
        if normal > 1e-10 or not (gap < 0.0001 and delta < 0.0001):
            raise ArithmeticError("Short list and rectangular expansion disagree")
        return dict(
            contexts=n,
            changed_rows=rows,
            changed_slots=choices,
            max_rank_drift=gap,
            max_nats_drift=delta,
            max_normalization=normal,
            exact=rows == 0,
        )


def parity(prompts, prior, cards):
    tally = Counter()
    original = load_rows(e.primary.raw(e.TASK, "shared", e.TASK), prior["outputs"][e.TASK]["file"])
    tested = load_rows(e.files(1)[1], cards[1]["file"])
    for a, b, q in zip(original, tested, prompts, strict=True):
        assert a["id"] == b["id"] == q["id"]
        left, right = a["reply"], b["reply"]
        tally.update(
            records=1,
            complete=int(left == right),
            actions=int(same_events(left, right)),
            pixels=int(left["answer"] == right["answer"]),
            stop=int(left["stop"] == right["stop"]),
        )
    return dict(tally)


def replay(prompts, cards, pen, k, device):
    batches = cards[k]["batches"]
    asked = {j for item in batches for j in item["address"]}
    original = {j: o for j, o in enumerate(load_rows(e.files(k)[1], cards[k]["file"])) if j in asked}
    saved = load_file(e.files(k)[2], device=str(device))
    tally = Counter()
    audit = Audit()
    for item in batches:
        group = item["address"]
        v = item["key"]
        px = saved[v + "-px"]
        roles = saved[v + "-roles"]
        results = paths.search(
            pen.writer.model, px, roles, paths=k, maximum=192, width=old.OPTIONS["width"], audit=audit
        )
        for j, r in zip(group, results, strict=True):
            page = e.external.page(prompts[j]).page
            record = e.record.write(page, paths.page.Answer.render(page, r.emission))
            exp = original[j]
            assert exp["id"] == prompts[j]["id"]
            tally.update(
                records=1,
                complete=int(record == exp["reply"]),
                actions=int(same_events(record, exp["reply"])),
                work=int(e.details(r) == exp["work"]),
            )
    assert tally["records"] == len(asked)
    return dict(batches=len(batches), matching=dict(tally), **audit.info())


def main(pin):
    start = perf_counter()
    e.src.bounds(16, True)
    if DEST.exists():
        raise FileExistsError(DEST)
    prompts, prior, cards = e.check(pin)
    identity = parity(prompts, prior, cards)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with old.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        first = old.energy(owner.gpus)
        pen, params = e.primary.restore("shared", e.TEACHER, owner.device)
        assert params == prior["parameters"]
        checks = {}
        for k in e.ARMS:
            checks[str(k)] = replay(prompts, cards, pen, k, owner.device)
            print("width", k, checks[str(k)], flush=True)
        last = old.energy(owner.gpus)
        cost = old.resources(start)
        e.primary.limits(cost)
        write(
            DEST,
            dict(
                pin=pin,
                code=sha(__file__),
                protocol=e.PLAN,
                parity=identity,
                checks=checks,
                cost=cost,
                start=first,
                end=last,
                board_joules=e.primary.fit.joules(first, last),
            ),
        )
        print("terminal", sha(DEST), identity, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
