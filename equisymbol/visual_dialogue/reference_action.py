"""Should this question open a dictionary? Counterbalanced visible actions."""

from dataclasses import dataclass
from math import isfinite
import torch
import numpy as np

from . import prompt, surface

START = (
    "Read the request in the image. Which tool should answer it? "
    "Choose the most specific suitable option. Return just one letter, A or B.\n"
)
BOOK = (
    "Consult the illustrated dictionary. Use for a Chinese character's historical "
    "forms or evolution, or for an English word's origin, roots, affixes, parts "
    "or the fields of an etymological entry."
)
DIRECT = (
    "Answer normally. Use for writing sentences and stories, translations, general "
    "knowledge, instructions, calculations, and all other requests."
)


def alternatives():
    return tuple(
        START + "A. " + a + "\nB. " + b for a, b in ((BOOK, DIRECT), (DIRECT, BOOK))
    )


@dataclass(frozen=True)
class Choice:
    first: tuple[float, float]
    second: tuple[float, float]

    def __post_init__(self):
        if any(
            len(pair) != 2 or not all(isfinite(x) for x in pair)
            for pair in (self.first, self.second)
        ):
            raise ValueError("Expected two finite pairs")

    @property
    def contrasts(self):
        a, b = self.first
        c, d = self.second
        return (a - b, d - c)

    @property
    def margin(self):
        return sum(self.contrasts) * 0.5

    @property
    def book(self):
        return self.margin > 0


def literal(tokenizer, letter):
    (symbol,) = tokenizer.encode(letter, add_special_tokens=False)
    if not 0 <= symbol < prompt.PAD:
        raise ValueError("Unprintable choice")
    return symbol


def carrier(positive, ids):
    """Restrict the two actions, then recover the actual ink before using it."""
    if len(set(ids)) != 2:
        raise ValueError("The two marks must be distinct")
    values = np.full(prompt.END + 1, -np.inf, dtype=np.float32)
    values[ids[0 if positive else 1]] = 0
    stroke = surface.Surface()
    stroke.step(values)
    result = stroke.finish()
    if result.text != ("A" if positive else "B") or result.displayed.unidentified:
        raise ArithmeticError("Action did not survive")
    return result.displayed.payload


@torch.inference_mode()
def decide(net, proc, photo):
    if net.training or not 1 <= photo.length <= prompt.ASK:
        raise ValueError("One question image required")
    tokenizer = proc.tokenizer
    prompts = [
        prompt.Prompt(prompt.script(tokenizer, [None, stage], [photo.length]), (photo,))
        for stage in alternatives()
    ]
    ids = [literal(tokenizer, letter) for letter in "AB"]
    trunk = net.model
    args, _, _ = prompt.batch(trunk, prompts, device=trunk.device, pad_left=True)
    hidden = trunk(**args, use_cache=False).last_hidden_state[:, -1:, :]
    values = net.lm_head(hidden)[:, 0, ids].float().cpu().tolist()
    choice = Choice(*map(tuple, values))
    return choice, carrier(choice.book, ids)
