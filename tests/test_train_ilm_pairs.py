from hashlib import sha256
import json
import pytest
from radial.ilm.paired import Reader
from radial.ilm import train_pairs as tool


def test_records_and_checkpoint(tmp_path):
    source = tmp_path / "pairs.jsonl"
    r1 = dict(
        page="A 38",
        questions=[
            dict(ask="A?", first={"interval": [2, 2]}, second={"interval": [0, 1]}),
            dict(ask="Z?", first="absent", second="absent"),
        ],
    )
    r2 = dict(page="B 25", questions=[dict(ask="B?", first={"interval": [2, 2]})])
    source.write_text("\n".join(json.dumps(r) for r in [r1, r2]) + "\n")

    def fit(name, *etc):
        args = tool.parser().parse_args(
            [
                str(source),
                "--output",
                str(tmp_path / name),
                "--epochs",
                "2",
                "--batch",
                "1",
                "--every",
                "4",
                *etc,
            ]
        )
        return tool.run(args)

    old = fit("straight")
    first = fit("piece", "--until", "2")
    assert first["step"] == 2
    pin = sha256((tmp_path / "piece" / "status.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        fit("piece", "--resume", "123")
    with pytest.raises(ValueError):
        fit("piece", "--resume", pin, "--independent")
    final = fit("piece", "--resume", pin)
    assert old["weights"] == final["weights"] and final["complete"]
    path = tmp_path / "piece" / "reader.safetensors"
    Reader.load(path, final["weights"])
    x = fit("continue", "--weights", str(path), "--sha256", old["weights"])
    assert x["config"]["initial"] == old["weights"] and x["weights"] != old["weights"]
    assert x["config"]["corpus"]["unknown"] == 1


def test_fields():
    assert tool.label({"box": [1, 2, 3.5, 4]}).rectangle[2] == 3.5
    for item in [1.2, True, {"box": [True, 2, 3, 4]}, {"interval": [0, False]}, {"interval": [3]}]:
        with pytest.raises(ValueError):
            tool.label(item)
