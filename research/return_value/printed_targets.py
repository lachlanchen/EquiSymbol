"""Train with separate names for the window labels and expression labels.

Use this module with train's original arguments. The previous pilot stopped
in the fourth objective before writing any checkpoint. The data, step order,
loss and initialization in the course remain immutable.
"""

import sys

import numpy as np
import torch

from . import learning, train


class PrintedTargets(learning.Printed):
    """Keep the base class's temporary host array away from Printed.labels."""

    def __init__(self, root):
        super().__init__(root)
        # Lesson built the device tensor during initialization. Preserve its
        # backing array and check it before exposing the class-level method.
        self.window_targets = vars(self).pop("labels")
        assert isinstance(self.window_targets, np.ndarray)
        assert torch.equal(
            self.target.cpu(),
            torch.as_tensor(self.window_targets, dtype=torch.long),
        )
        assert callable(self.labels)


def main(*args):
    original = learning.Printed
    try:
        learning.Printed = PrintedTargets
        train.main(*args)
    finally:
        learning.Printed = original


if __name__ == "__main__":
    main(*sys.argv[1:])
