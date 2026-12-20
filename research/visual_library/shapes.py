"""Deterministic family sampling helpers, separate from the renderer."""

from equisymbol.visual_dialogue.volume import rank


def choose(s):
    return int(rank(s)[:12], 16)


def title_key(row):
    return row["pool"] + "/" + row["rank"]
