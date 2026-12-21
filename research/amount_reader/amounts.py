"""Word-level annotations for receipt numbers. No text at prediction time."""

import re
from . import study as s

RUN = re.compile(r"[+-]?[0-9]+(?:[.,][0-9]+)*")


def word(raw, W, H):
    hits = RUN.findall(raw["text"])
    if not hits:
        return None
    q = raw["quad"]
    x = [float(q[f"x{i}"]) for i in range(1, 5)]
    y = [float(q[f"y{i}"]) for i in range(1, 5)]
    left, t = max(0, int(min(x))), max(0, int(min(y)))
    r, b = min(W, int(max(x))), min(H, int(max(y)))
    box = [left, t, r, b] if left < r and t < b else None
    # Estimate the rise of the baseline per horizontal pixel on the reduced page.
    width = (x[1] + x[2] - x[0] - x[3]) / 2
    height = (y[2] + y[3] - y[0] - y[1]) / 2
    if min(width, height) < 1 or box is None:
        geometry = None
    else:
        geometry = [
            sum(x) / (4 * W),
            sum(y) / (4 * H),
            width / W,
            height / H,
            (y[1] + y[2] - y[0] - y[3]) / (2 * width) * W / H,
        ]
    return dict(amount=hits[-1], box=box, geometry=geometry)


def label(ann):
    """Keep all readable alternatives for scoring, plus numeric distractors."""
    sz = ann["meta"]["image_size"]
    W, H = sz["width"], sz["height"]
    rows = [[] for _ in s.ROLES]
    candidates = []
    for line in ann["valid_line"]:
        added = []
        for w in line["words"]:
            if w["is_key"]:
                continue
            piece = word(w, W, H)
            if piece is not None:
                added.append(len(candidates))
                candidates.append(piece)
        category = line["category"]
        if category in s.ROLES:
            rows[s.ROLES.index(category)].append(added[-1] if added else None)
    values = []
    for hits in rows:
        if not hits:
            values.append(dict(status="absent", target="?", ids=[]))
        else:
            ids = [i for i in hits if i is not None]
            choices = {candidates[i]["amount"] for i in ids}
            if len(choices) != 1:
                values.append(
                    dict(
                        status="conflict" if ids else "unreadable", target=None, ids=ids
                    )
                )
            else:
                values.append(
                    dict(status="present", target=next(iter(choices)), ids=ids)
                )
    return dict(size=[W, H], values=values, candidates=candidates)
