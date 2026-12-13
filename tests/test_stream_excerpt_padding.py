import numpy as np
from research.train_stream_excerpts import batch_cost
from research.stream_edition_data import Schedule


def test_repadding_takes_the_maximum_after_splitting():
    class Example(Schedule):
        def __init__(self):
            self.lengths = np.array([509] * 16 + [504] * 16, dtype=np.int64)
            self.idx = {"reply": np.ones(32, dtype=np.int64)}

        def groups(self, epoch):
            return [np.arange(32)]

    e = Example()
    # Sealing over the entire update would allow 32 x 512.
    runs = batch_cost(e)
    assert runs["micro"] == 2 and runs["padded"] == (512 + 504) * 16
    e.lengths[-1] = 505
    full = batch_cost(e)
    assert full["micro"] == 2 and full["padded"] == 32 * 512
    assert runs["shapes"] != full["shapes"]
