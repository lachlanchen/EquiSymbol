from research.reading_room_encoder import compare, trial
from equisymbol.document_eye import loan
import numpy as np


def test_no_positive_decision_on_one_different_reply_or_nonleading_permutation():
    def sample():
        for i in range(36):
            r = dict(
                order=True,
                first=True,
                tied=True,
                vector=0.0,
                score=0.0,
                rgb=True,
                seconds=0.2,
                stage_s=0.16,
                stage_bytes=1024,
            )
            if i % 4 < 2:
                r.update(steps=40, total_s=1.0, reply=True)
            if i % 4 == 1:
                r.update(regular=3, ordinary_s=3.0, natural=True)
            yield r

    data = list(sample())
    report = compare.summary(data)
    assert report["match"] and report["conversations"] == 9
    for k in ("reply", "order", "rgb", "first", "tied"):
        data[0][k] = False
        assert not compare.summary(data)["match"]
        data[0][k] = True


def test_new_index_rejected_after_damage(tmp_path):
    tmp_path.chmod(0o700)
    rgb = ("0" * 64,)
    path = loan.save(
        tmp_path, "1" * 64, loan.routes.Frames(rgb, np.eye(1, 2048, dtype=np.float32))
    )
    trial.tamper(path, "1" * 64, rgb)
    assert loan.read(path, "1" * 64, rgb).identities == rgb
