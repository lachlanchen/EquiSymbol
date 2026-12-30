"""A language body proposes strips. The native model reads the picture and guides the pen."""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from math import isfinite

import torch
import torch.nn.functional as F

from . import first_mark as marks
from .first_mark_visual import Forecast

BLOCKS = 10
RANK = 32
CONDITIONS = ("stock", "adapted", "guided", "mixed")
WEIGHTS = "deltas.safetensors"


def language(device, *, seed=30270143):
    """Load a pinned local snapshot once and discard the unused image branch."""
    from transformers import Qwen3VLForConditionalGeneration
    from radial import stream_visual_slots as disk
    from .visual_dialogue.network import Update

    files = disk.verified()
    generator = Qwen3VLForConditionalGeneration.from_pretrained(
        disk.ROOT,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    trunk = generator.model.eval().requires_grad_(False)
    if (
        trunk.language_model.embed_tokens.weight.data_ptr()
        != generator.lm_head.weight.data_ptr()
    ):
        raise ValueError("The language body requires a tied table")
    if trunk.language_model.config.eos_token_id != marks.END or generator.training:
        raise ValueError("Incompatible local language model")

    def count(m):
        return sum(p.numel() for p in m.parameters())

    info = dict(
        base=files["model.safetensors"]["sha256"],
        revision=disk.REV,
        checkpoint=count(generator),
        language=count(trunk.language_model),
        removed=count(trunk.visual),
    )
    del generator
    del trunk.visual
    torch.manual_seed(seed)
    update = Update(trunk, blocks=BLOCKS, rank=RANK)
    info.update(resident=count(trunk), trainable=count(update), seed=seed)
    if (
        info["resident"] != info["language"]
        or info["resident"] + info["removed"] != info["checkpoint"]
    ):
        raise ValueError("Unaccounted weights")
    return trunk.to(device), update.to(device), info


def restore(update, path, pin):
    from safetensors.torch import load_file
    from radial.stream_shelf import file_hash

    target = Path(path)
    if file_hash(target) != pin:
        raise ValueError("Unrecognized adaptation")
    values = load_file(target)
    if not all(
        t.dtype == torch.float32 and torch.isfinite(t).all() for t in values.values()
    ):
        raise ValueError("Invalid learned update")
    update.load_state_dict(values, strict=True)
    return update.eval().requires_grad_(False)


def pad_prompts(prompts, device):
    if not prompts or min(map(len, prompts)) < 1:
        raise ValueError("Empty prompt")
    width = max(map(len, prompts))
    rows = torch.tensor(
        [(marks.PAD,) * (width - len(p)) + tuple(p) for p in prompts],
        dtype=torch.long,
        device=device,
    )
    mask = rows.ne(marks.PAD).long()
    return rows, mask


def advance(lm, token, mask, cache):
    pos = (mask.cumsum(1) - 1).clamp(min=0)[:, -token.shape[1] :]
    out = lm(
        input_ids=token,
        attention_mask=mask,
        position_ids=pos,
        use_cache=True,
        past_key_values=cache,
        return_dict=True,
    )
    return out.last_hidden_state[:, -1], out.past_key_values


@dataclass(frozen=True)
class Answer:
    surface: object
    trace: tuple
    stop: str


def finish(book, history):
    ids = []
    n = 0
    stop = None
    for t in history:
        if stop is not None:
            raise ValueError("Action after termination")
        i, q, p, m, r = t
        if (
            any(not isinstance(x, float) for x in (q, p, m, r))
            or not isinstance(i, int)
            or isinstance(i, bool)
        ):
            raise ValueError("Invalid trace")
        if not (
            all(isfinite(x) and x <= 1e-5 for x in (q, p, m)) and 0 < r <= 1.000001
        ):
            raise ArithmeticError("Invalid writing law")
        if i == marks.END:
            stop = "eos"
        elif n + len(book.actions[i]) > marks.LIMIT:
            stop = "cap"
        else:
            ids.append(i)
            n += len(book.actions[i])
    if stop is None:
        raise ValueError("Incomplete answer")
    return Answer(book.cells_for(ids), tuple(history), stop)


class Author:
    def __init__(self, book, trunk, update, writer):
        self.book = book
        self.trunk = trunk
        self.update = update
        self.writer = writer
        self.device = trunk.language_model.embed_tokens.weight.device
        self.law = marks.Distribution(book, self.device)
        if self.trunk.training or self.update.training or self.writer.training:
            raise ValueError("Use restored models")

    @torch.inference_mode()
    def answer(self, prompts, readings, mode):
        if mode not in CONDITIONS or not 0 < len(prompts) == len(readings):
            raise ValueError("Invalid request")
        with self.update.apply_to(self.trunk) if mode != "stock" else nullcontext():
            return self._write(prompts, readings, mode)

    def _write(self, prompts, readings, mode):
        lm = self.trunk.language_model
        token, mask = pad_prompts(prompts, self.device)
        size = len(prompts)
        cache = None
        odds = torch.zeros((size, 2), device=self.device, dtype=torch.float64)
        live = [True] * size
        lengths = [0] * size
        histories = [[] for _ in prompts]
        additions = [() for _ in prompts]
        guided = mode in ("guided", "mixed")

        def cast():
            return torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            )

        with cast():
            fore = Forecast(self.writer, readings, self.book.space) if guided else None
        for _ in range(marks.LIMIT + 1):
            last, cache = advance(lm, token, mask, cache)
            raw = F.linear(last, lm.embed_tokens.weight).index_select(1, self.law.ids)
            if fore is not None:
                with cast():
                    now, second = fore.next(additions)
                dist = self.law.combine(raw, now, second, odds)
                decision = dist.visual if mode == "guided" else dist.mixture
                rem = dist.remainder
            else:
                decision = raw.double().log_softmax(-1)
                dist = marks.Lift(decision, decision, decision, None)
                rem = torch.ones_like(odds[:, 0])
            # The table is in increasing language address order, including stop last.
            chosen = decision.argmax(-1, keepdim=True)

            def select(x):
                return x.gather(1, chosen)[:, 0]

            lp, lq, lmarg = select(dist.visual), select(dist.base), select(dist.mixture)
            odds = odds + torch.stack((lq, lp), -1)
            token = self.law.ids[chosen]
            mask = F.pad(mask, (0, 1), value=1)
            values = torch.stack((token[:, 0], lq, lp, lmarg, rem), -1).tolist()
            for j, (ind, q, p, m, r) in enumerate(values):
                additions[j] = ()
                if live[j]:
                    i = int(ind)
                    histories[j].append((i, q, p, m, r))
                    steps = self.book.actions[i]
                    lengths[j] += len(steps)
                    if not steps or lengths[j] > marks.LIMIT:
                        live[j] = False
                    else:
                        additions[j] = steps
            if not any(live):
                break
        return [finish(self.book, h) for h in histories]
