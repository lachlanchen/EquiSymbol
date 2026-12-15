from types import SimpleNamespace
import numpy as np
from research import ilm_external_overlap as check


def test_field_and_double_window():
    # Force byte boundaries within supplementary characters and the last 47-scalar substring.
    texts = [
        "Anothér Mark",
        "12345678",
        "same01234567",
        "diff01234567",
        "abc𠮷efgh",
        "水" * 60 + "文",
        "無" * 47 + "新",
    ]
    fields = [
        "X" * 88 + "anothér \n MARK, SAME01234567",
        "1234",
        "5678",
        "Abc𠮷efgh。水。" * 6,
        "水" * 46 + "文",
        "無" * 46,
        "新",
    ]
    machine = check.Screen(texts)
    ids = np.array([t for s in fields for t in [257, *s.encode(), 256]], np.uint16)
    table = np.array([[1, j] for j in range(256)], np.uint8)
    reader = SimpleNamespace(inputs=[ids], header=(table.ctypes.data, 256, 2))
    stats, hits = machine.run(reader, 0, [])
    assert stats["records"] == len(fields)
    assert hits[:, 0].tolist() == [1, 0, 1, 0, 6, 1, 0]
    assert stats["hash_equal"] > stats["equal"] == 9
    for i, h in enumerate(hits):
        windows = list(check.parts(texts[i]))
        count = 0
        for f in fields:
            p = check.retained(f)
            count += sum(p[j : j + len(k)] == k for k in windows for j in range(len(p)))
        assert int(h[0]) == count
    _, after = machine.run(reader, 0, [(0, len(fields[0].encode()) + 2)])
    assert after[:, 0].tolist() == [0, 0, 0, 0, 6, 1, 0]
