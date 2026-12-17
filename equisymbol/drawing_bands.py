"""The native band coordinates are retained for a lossless horizontal return."""

import cv2

HEIGHT = 32


def scope(ink, boxes, i):
    """Include up to six outer rows of ink, stopping at the interline midpoint."""
    top = int(boxes[i, 1])
    bottom = int(boxes[i, 3])
    y = max(top - 6, (int(boxes[i - 1, 3]) + top) // 2 if i else 0)
    t = min(bottom + 6, (bottom + int(boxes[i + 1, 1])) // 2 if i + 1 < len(boxes) else len(ink))
    if not 0 <= y < t <= len(ink):
        raise ValueError("Invalid text band")
    patch = ink[y:t]
    view = cv2.resize(patch, (patch.shape[1], HEIGHT), interpolation=cv2.INTER_LINEAR)
    return y, t, view
