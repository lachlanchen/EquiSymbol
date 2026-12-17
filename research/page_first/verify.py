"""Audit actual packed layouts and the question independence of a retained page."""

import torch
from equisymbol.page_first import Field, split
from research.question_change import paths as d
from .learning import address, parts, companion, twins


def local(field, question):
    if len(field.sizes) != 1:
        raise ValueError("Take a single unpadded page")
    fields = field.words
    cut = int(split(fields))
    q, p = map(int, field.sizes[0])
    if fields[0, cut - 1] != 2 or fields[0, cut] != 2 or fields[0, -1] != 2:
        raise ValueError("Expected both delimiters and terminal marker")
    run = slice(0, cut) if question else slice(cut, None)
    cells = slice(0, q) if question else slice(q, q + p)
    words = fields[:, run].clone()
    words[:, 0] = 0
    flags = field.marks[:, cells].clone()
    if not question:
        flags -= cut
    layout = field.layout[:, cells].clone()
    layout[:, :, 8:] = 0
    return words, flags, field.optics[:, cells], layout


def single(field, index):
    n = int(field.sizes[index].sum())
    p = int((field.words[index] != 1).sum())
    return Field(
        field.words[index : index + 1, :p],
        field.marks[index : index + 1, :n],
        field.optics[index : index + 1, :n],
        field.layout[index : index + 1, :n],
        field.sizes[index : index + 1],
    )


@torch.no_grad()
def check_corpus(course):
    """On every training pair compare measured ink, positions, membership flags and runs."""
    _, _, _, pairs = d.raw()
    checks = []
    device = course.device
    sites = course.address
    at = torch.arange(course.words.shape[1], device=device)[None, :]
    for k in range(0, len(pairs), 1024):
        idx = torch.as_tensor(pairs[k : k + 1024].astype("int64"), device=device)
        batch = course.rows[idx]
        words = course.words[idx]
        first = split(words.flatten(0, 1)).reshape(len(idx), 2)
        q, p = batch[:, :, 2], batch[:, :, 3]
        tests = [
            (p[:, 0] == p[:, 1]).all(),
            ((words == 2).sum(2) == 3).all(),
            ((words != 1).sum(2) - first).diff(dim=1).eq(0).all(),
        ]
        left = at + first[:, 0:1]
        right = at + first[:, 1:2]
        width = words.shape[2]
        match = words[:, 0].gather(1, left.clamp_max(width - 1)) == words[:, 1].gather(
            1, right.clamp_max(width - 1)
        )
        tests.append((match | (left >= width) | (right >= width)).all())
        live = sites[None, :] < p[:, 0:1]
        x = batch[:, :, 1] + q
        a = (x[:, 0:1] + sites[None, :]).masked_fill(~live, 0)
        b = (x[:, 1:] + sites[None, :]).masked_fill(~live, 0)
        tests.extend(
            [
                (course.ink[a] == course.ink[b]).all(),
                (course.layout[a][:, :, :8] == course.layout[b][:, :, :8]).all(),
            ]
        )
        mx = course.marks[a].long() - first[:, 0:1]
        my = course.marks[b].long() - first[:, 1:]
        tests.append(((mx == my) | ~live).all())
        tests.append((((mx & 1023) > 0) | ~live).all())
        changed = (course.layout[a][:, :, 8:] != course.layout[b][:, :, 8:]).any(2).any(1)
        virtual = (mx[:, 0] & 1023) > 1
        checks.append(
            torch.stack([*tests, (q[:, 0] != q[:, 1]).sum(), changed.sum(), live.sum(), virtual.sum()])
        )
    values = torch.stack(checks).cpu()
    assert values[:, :-4].all(), values.min(dim=0)
    widths, changed, cells, virtual = map(int, values[:, -4:].sum(0))
    assert len(pairs) == 45842 and widths and changed
    return dict(
        pairs=len(pairs),
        unequal_query_width=widths,
        changed_matches=changed,
        cells=cells,
        initial_run_without_first_physical_cell=virtual,
        same=True,
    )


@torch.no_grad()
def verify(run, course):
    """Use the first paired batch with a different question length."""
    i = next(j for j, b in enumerate(course.plan) if b.pairs and unequal(course, j))
    field, _, pairs = course[i]
    question = field.sizes[: 2 * pairs, 0].reshape(pairs, 2)
    k = int((question[:, 0] != question[:, 1]).nonzero()[0, 0])
    x, y = [single(field, 2 * k + h) for h in range(2)]
    assert all(torch.equal(a, b) for a, b in zip(local(x, False), local(y, False), strict=True))
    student = run.model.eval()
    whole = student.states(field)
    p = address(field.words)
    other = companion(field.words, pairs)
    common, difference = parts(whole.joint, p, other)

    def drift(a, b):
        assert torch.equal(a.isfinite(), b.isfinite())
        return float(torch.where(a.isfinite(), (a - b).abs(), 0).max())

    def difference_between_pair(z, negate=False):
        b = twins(z, other)
        return drift(
            ((-1 if negate else 1) * b).masked_fill(~p[: len(b), :, None], 0),
            z[: len(b)].masked_fill(~p[: len(b), :, None], 0),
        )

    assert (
        difference_between_pair(common) < 1.0e-6 and difference_between_pair(difference, True) < 1.0e-6
    )
    change = difference_between_pair(whole.store)
    report = dict(
        batch=i,
        pairs=pairs,
        index=k,
        early_difference=change,
        late_difference=difference_between_pair(whole.joint),
        q=[int(x.sizes[0, 0]), int(y.sizes[0, 0])],
        p=int(x.sizes[0, 1]),
    )
    if not student.joint:
        page = student.retain(*local(x, False), question=False)
        stats = []
        for f in (x, y):
            prompt = student.retain(*local(f, True), question=True)
            cached = student.read_memory(f, prompt, page)
            joint = student(f)
            stats.append(drift(cached, joint))
            torch.testing.assert_close(cached, joint, atol=0.002, rtol=1.0e-4)
        assert change < 0.002, change
        report.update(one_memory=True, score_difference=stats)
    student.train()
    return report


def unequal(course, i):
    batch = course.plan[i]
    q = course.rows[list(batch.ids[: 2 * batch.pairs]), 2].reshape(-1, 2)
    return bool((q[:, 0] != q[:, 1]).any())
