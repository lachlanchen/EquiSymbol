"""A complete CLI from a fresh source in a temporary installation."""

from collections import Counter, defaultdict
import json
import subprocess
import sys
import torch

from safetensors.torch import save_file

from radial import stream_glance_cpu as native, stream_print_link as metric
from radial.stream_glance import Selector
from radial.stream_folio import Folio
from radial.stream_shaping import Shaper
from radial.stream_ink_sheet import sheet, unpack
from research import time_stream_link as bench, train_stream_link as training
from research.stream_legend import write, sha


def test_one_process(tmp_path):
    torch.manual_seed(97)
    a = tmp_path / native.FOLDER / "find-shift.json"
    b = tmp_path / metric.FOLDER / "fit.json"
    save_file(Selector("shift").state_dict(), str(tmp_path / "a"))
    save_file(training.Metric().state_dict(), str(tmp_path / "b"))
    write(
        a,
        dict(
            arm="shift",
            stage="find",
            steps=13575,
            total=13575,
            file="a",
            weights=sha(tmp_path / "a"),
            parameters=native.PARAMETERS,
        ),
    )
    write(
        b,
        dict(
            parameters=metric.PARAMETERS,
            file="b",
            sha256=sha(tmp_path / "b"),
            thresholds=[metric.MINIMUM, metric.MARGIN],
        ),
    )
    shaper = Shaper()
    q = shaper("雨停了吗？").cells
    p = shaper("雨已经停了。")
    press = training.reserve.Press()
    other, _, _ = press.replace(p.cells, training.reserve.labels(p), {}, Counter(), defaultdict(set))
    assert other != p.cells
    path = tmp_path / "source.html"
    path.write_bytes(sheet(other))
    dest = tmp_path / "result"
    cmd = [
        sys.executable,
        "-m",
        "radial.quote_glance_cpu",
        "--fit",
        sha(a),
        "--link",
        sha(b),
        "--root",
        str(tmp_path),
        "--source-sheet",
        str(path),
        "--question",
        "雨停了吗？",
        "--output",
        str(dest),
    ]
    details = json.loads(subprocess.check_output(cmd, timeout=140))
    assert details["link"] == sha(b) and details["parameters"] == 402274
    assert not details["torch_imported"] and details["projection"] is None
    y = Folio.read((dest / "answer.png").read_bytes())
    assert y == unpack((dest / "answer.html").read_bytes())
    assert y == other.take(range(details["start"], details["end"]))
    net = native.Reader.load(sha(a), root=tmp_path)
    matcher = metric.Link.load(sha(b), root=tmp_path)
    state, links = matcher.apply(net.observe(q, other))
    expected = native.decode(net.logits(state), other)
    assert y == expected.pictures and len(links) == len(details["new_correspondences"])
    assert expected.coordinate == (dest / "answer.edge").read_bytes()


def test_summary():
    rows = []
    for i in range(4):
        for arm in ("exact", "learned"):
            rows.append(
                dict(
                    round=i,
                    arm=arm,
                    seconds=i + 1,
                    link=0.1,
                    observe=0.2,
                    final=0.3,
                    links=i,
                    address=i > 0,
                    original=True,
                    confidence_error=0.0,
                )
            )
    report = bench.reduce(rows, 1)
    assert report["exact"]["seconds_per_request"] == 3 and not report["exact"]["comparable"]
    assert report["learned"]["addresses"] == 3 and report["learned"]["pictures"] == 4
