"""Run the frozen line recognizer on the device already owned by this reader."""

from contextlib import contextmanager
from threading import RLock

import torch
from .visual_dialogue.printed_question import Eye

_lock = RLock()


@contextmanager
def precision():
    # The room serializes inference. Do not change precision for the language model.
    with _lock:
        paths = (
            torch.backends.cudnn.conv,
            torch.backends.cudnn.rnn,
            torch.backends.cuda.matmul,
        )
        previous = [x.fp32_precision for x in paths]
        try:
            for x in paths:
                x.fp32_precision = "ieee"
            yield
        finally:
            for x, prior in zip(paths, previous, strict=True):
                x.fp32_precision = prior


class DeviceEye(Eye):
    """Use the same segmentation and CTC inference. Only the tensor device changes."""

    def __init__(self, device):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("The accelerated camera requires a CUDA reader")
        super().__init__()
        with precision():
            self.model.to(device)

    @torch.inference_mode()
    def read(self, raw):
        with precision():
            return super().read(raw)
