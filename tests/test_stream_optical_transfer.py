from base64 import b64encode
from zipfile import ZipFile
import numpy as np
import pytest

from radial.stream_codec import END
from radial.stream_optical_words import encode
from research import emit_stream_reading_transfer as run
from research.verify_stream_reading_transfer import check_reply, unpack


def test_image_address_is_decoded_from_parity_lines():
    s = "abdc"
    data = b"".join(encode(k) for k in range(4))
    prob = np.array([[0.9] * 4, [0.01] * 4], dtype="<f4")
    line = dict(code=b64encode(data), belief=b64encode(prob.tobytes()), text=s)
    assert unpack(s, line, 4).tolist() == [0, 1, 2, 3]
    changed = b64encode(data[:3] + bytes([1]) + data[4:])
    with pytest.raises(AssertionError):
        unpack(s, dict(line, code=changed), 4)


def test_incomplete_source_is_kept_as_a_failure():
    source = dict(
        task="read",
        lang="zh",
        source="甲",
        donor="v",
        questions=["乙"],
        camera={"clean": {"file": None}},
        print="P",
        ask=["Q"],
    )
    data = {"v": dict(print="D")}
    seen = {
        ("field", "P"): {"text": "丙"},
        ("field", "Q"): {"text": "丁"},
        ("field", "D"): {"text": "戊"},
    }

    def ask(name):
        return run.query(data, seen, name, "field", source, 0)

    assert ask("clean-projection") is None
    assert ask("both").startswith("丙\n丁\n")
    assert ask("swapped").startswith("戊\n乙\n")
    assert ask("omitted").startswith("\n乙\n")


def test_every_actual_token_has_a_physical_return(tmp_path):
    codec, joint = run.lexicon()
    for text in ("", "𡚾", "CJK 的圖形", "a b"):
        seq = codec.encode(text) + [END]
        obs = dict(
            task="read",
            ids=seq,
            logps=[-1.0] * len(seq),
            valid_utf8=True,
            stop="eos",
            prompt=[1],
            text=text,
        )
        blob, address = run.physical(joint, obs)
        with ZipFile(tmp_path / "visible.zip", "w") as f:
            f.writestr(address, blob)
        with ZipFile(tmp_path / "visible.zip") as f:
            assert check_reply(f, joint.alphabet, joint, dict(obs, wire=address)) == len(text)
