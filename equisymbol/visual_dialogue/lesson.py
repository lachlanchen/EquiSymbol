"""Continue an 8B reader one visual example at a time, without keeping activations on disk.

The teacher reads the exact words, the student reads the pictured request.
Only previous answer symbols enter the causal inputs. For a user photograph
of the question, the teacher needs a paired transcription during fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from . import (
    ink_prediction as objective,
    network,
    prompt,
    shared_reader,
    sightline,
    proper_prediction,
)

TILE = 32
MAX_REPLY = 64
SEED = 1200418


@dataclass(frozen=True)
class Lesson:
    teacher: prompt.Prompt
    student: prompt.Prompt
    target: tuple[int, ...]


def encode(tokenizer, text):
    if (
        not isinstance(text, str)
        or not text.strip()
        or len(text) > 8192
        or "<|" in text
    ):
        raise ValueError("A lesson needs nonempty text without control codes")
    ids = tuple(tokenizer.encode(text, add_special_tokens=False))
    if (
        not ids
        or any(not 0 <= j < prompt.PAD for j in ids)
        or tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        != text
    ):
        raise ValueError("The text must round-trip through the reader's alphabet")
    return ids


def target(tokenizer, text):
    ids = encode(tokenizer, text)
    if len(ids) >= MAX_REPLY:
        raise ValueError("Shorten the answer. A stop uses the final position.")
    return (*ids, prompt.END)


def make(reader, question, answer, *, page=None, pictured=None, phrase=False):
    """Use the same projections as Reader.photograph or a question without a page."""
    tok = reader.proc.tokenizer
    if phrase and (pictured is not None or page is None):
        raise ValueError(
            "Use a text question and page for the extra short-answer request"
        )
    if phrase:
        question += shared_reader.SUFFIX
    encode(tok, question)
    labels = target(tok, answer)
    q = reader.inspect(question)
    if q.lexical(tok) != question:
        raise ValueError("Teacher needs an exact question")
    v = q if pictured is None else reader.inspect(pictured)
    if page is None:
        teacher, direct = sightline.native(reader.proc, q, None, False, "whole", False)
        student, lexical = sightline.native(reader.proc, v, None, False, "whole", True)
    else:
        sheet = reader.inspect(page)
        teacher, line = shared_reader.picture_prompt(reader.proc, sheet, q, sight=False)
        student, extra = shared_reader.picture_prompt(reader.proc, sheet, v, sight=True)
        direct, lexical = line == question, extra is not None
    if not direct or lexical:
        raise ValueError("Expected one typed and one pictured question")
    if len(student.planes) != len(teacher.planes) + 1:
        raise ValueError("Missing request image")
    return Lesson(teacher, student, labels)


def logits(output, *, pad=prompt.PAD, end=prompt.END):
    return torch.cat((output[..., : pad + 1], output[..., end : end + 1]), dim=-1)


@torch.no_grad()
def derivative(
    head,
    student,
    teacher,
    y,
    levels,
    scale,
    *,
    pad=prompt.PAD,
    end=prompt.END,
    tile=TILE,
):
    """Apply the exact grouped objective without a history by vocabulary gradient tape."""
    if (
        tile < 1
        or student.ndim != 2
        or head.bias is not None
        or head.weight.requires_grad
    ):
        raise ValueError("Expected a frozen linear head")
    if not len(student) == len(y) > 0 or (
        levels is not None and (teacher is None or teacher.shape != student.shape)
    ):
        raise ValueError("Misaligned answers")
    if not 0 < scale <= 1 or not (pad + 1 < end < len(head.weight)):
        raise ValueError("Invalid loss weight or ending")
    total = student.new_zeros((4,), dtype=torch.float64)
    grad = torch.empty_like(student)
    norm = scale / len(y)
    for i in range(0, len(y), tile):
        rows = slice(i, i + tile)
        t = (
            logits(head(teacher[rows]), pad=pad, end=end)
            if levels is not None
            else None
        )
        q = logits(head(student[rows]), pad=pad, end=end)
        if isinstance(levels, proper_prediction.Power):
            m, v = proper_prediction.values_and_gradient(
                q, t, y[rows], levels.hierarchy
            )
        else:
            m, v = objective.values_and_gradient(q, t, y[rows], levels)
        total[0] += m["ce"].sum()
        total[2] += m["correct"].sum()
        total[3] += len(q)
        if levels is not None:
            total[1] += m["levels"].mean(dim=1).sum()
        # Include the first (pad) stop, skipped roles have exactly zero gradient.
        v.mul_(norm)
        g = student.new_zeros((len(q), len(head.weight)))
        g[:, : pad + 1] = v[:, :-1]
        g[:, end] = v[:, -1]
        grad[rows] = g @ head.weight
        del g, v, q, t, m
    total[:2] /= len(y)
    return grad, total


def preceding(x, n, size):
    if x.ndim != 3 or x.shape[0] != 1 or not (1 <= n <= n + size - 1 <= x.shape[1]):
        raise ValueError("Invalid causal positions")
    return x[0, n - 1 : n - 1 + size]


@torch.no_grad()
def inputs(net, lesson, teach=True):
    """Freeze the reference before attaching the locally learned matrices."""
    y = lesson.target
    if not y or y[-1] != prompt.END or any(not 0 <= j < prompt.PAD for j in y[:-1]):
        raise ValueError("Invalid target history")
    trunk = net.model
    if trunk.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("The backbone must be frozen in evaluation mode")
    device = net.lm_head.weight.device
    labels = torch.tensor((*y[:-1], prompt.PAD + 1), device=device)
    teacher = None
    if teach:
        args, [start], _ = prompt.batch(
            trunk, [lesson.teacher], device=device, completion=[y], pad_to=8
        )
        teacher = preceding(
            network.full(trunk, args).last_hidden_state, start, len(y)
        ).clone()
        del args
    args, [start], _ = prompt.batch(
        trunk, [lesson.student], device=device, completion=[y], pad_to=8
    )
    encoded = network.encode(trunk, args)
    return encoded, args["position_ids"], start, labels, teacher


def example(net, delta, levels, lesson, scale):
    if delta.in_use:
        raise ValueError("The local update would contaminate the teacher")
    x, positions, start, labels, t = inputs(net, lesson, levels is not None)
    with delta.apply_to(net.model):
        states = network.complete(net.model, x, positions)
        z = preceding(states, start, len(labels))
        grad, metrics = derivative(net.lm_head, z, t, labels, levels, scale)
        z.backward(grad)
    return metrics


def rate(index, steps, peak):
    if not (1 <= index <= steps and math.isfinite(peak) and 0 < peak <= 0.01):
        raise ValueError("Invalid learning schedule")
    warm = math.ceil(steps / 20)
    if index <= warm:
        return peak * index / warm
    return peak * (0.55 + 0.45 * math.cos(math.pi * (index - warm) / (steps - warm)))


def optimize(net, delta, op, levels, stream, count, lr):
    if count < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid step")
    for group in op.param_groups:
        group["lr"] = lr
    op.zero_grad(set_to_none=True)
    total = net.lm_head.weight.new_zeros((4,), dtype=torch.float64)
    rows = 0
    for item in stream:
        total += example(net, delta, levels, item, 1 / count)
        rows += 1
        del item
    if rows != count or any(p.grad is None for p in delta.parameters()):
        raise ValueError("Incomplete optimizer step")
    norm = torch.nn.utils.clip_grad_norm_(
        delta.parameters(), 1.0, error_if_nonfinite=True
    )
    if not bool(torch.isfinite(total).all()):
        raise ArithmeticError("Nonfinite loss")
    op.step()
    op.zero_grad(set_to_none=True)
    ce, aux, correct, tokens = total.tolist()
    return dict(
        answers=rows,
        actions=int(tokens),
        nll=ce / rows,
        distance=aux / rows,
        correct=int(correct),
        norm=norm.item(),
        rate=lr,
    )
