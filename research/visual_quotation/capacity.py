"""Count unique parameter entries and other state on both authenticated reading paths.

The earlier writer is a lower bound for the complete earlier path. It
shares its language trunk with the title reader. Do not add it twice.
"""

import json
import math
from . import study as s
from .study import c


def header(path, pin):
    path = c.check(path, pin)
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        assert 2 <= size <= 1 << 23
        parts = json.loads(f.read(size))
    parts.pop("__metadata__", None)
    offset = parameters = state = 0
    kinds = {}
    for name, z in sorted(parts.items(), key=lambda it: it[1]["data_offsets"][0]):
        a, b = z["data_offsets"]
        n = math.prod(z["shape"])
        assert a == offset and b - a == n * {"F32": 4, "BF16": 2, "I64": 8}[z["dtype"]]
        offset = b
        if name.endswith((".num_batches_tracked", ".running_mean", ".running_var")):
            state += n
        else:
            assert name.endswith((".weight", ".bias", ".expand", ".reduce"))
            parameters += n
        kinds[z["dtype"]] = kinds.get(z["dtype"], 0) + n
    assert 8 + size + offset == path.stat().st_size
    return dict(
        sha256=pin,
        parameters=parameters,
        buffers=state,
        dtypes=kinds,
        tensors=len(parts),
        file_bytes=path.stat().st_size,
    )


def run():
    t = c.start()
    service = c.read(
        s.path("service"),
        "9dcf417e75cb76ef90e156f8b11d937042e548fcfcf7f9341a2bd41970b07e9c",
    )
    result = c.read(
        s.path("result"),
        "7c11337006f233c9b7b49d53a662390ced76090811a7510f3f03485126b3de65",
    )
    large = c.BASE / "consultation/free.json"
    earlier = c.read(
        large, "f53911fc4223fb94c5cc7ff5756a4a37a27ba5a53a7e8c184c5fe7ade914c8fa"
    )
    assert earlier["requests"] == 512
    info = earlier["model"]["writer"]
    release = s.MODEL / "weights.json"
    small = c.read(release, service["bindings"][str(release)])["weights"]
    assert small["layout.safetensors"] == info["detector"]
    compact = {k.split(".")[0]: header(s.MODEL / k, v) for k, v in small.items()}
    writer = {
        "backbone": header(c.ML / "base/model.safetensors", info["base"]),
        "adapter": header(
            c.HOME / "visual-dialogue/predict.safetensors", info["adapter"]
        ),
        "page_detector": compact["layout"],
    }
    assert {k: z["parameters"] for k, z in writer.items()} == info["components"]
    assert compact["layout"]["parameters"] == service["page_detector_parameters"]
    for k, v in service["dimensions"]["networks"].items():
        assert compact[k]["parameters"] == v

    def totals(x):
        return {
            name: sum(r[name] for r in x.values())
            for name in ("parameters", "buffers", "file_bytes")
        }

    a, b = totals(writer), totals(compact)
    assert a["parameters"] == info["parameters"]
    score = result["groups"]["original"]["all"]["scores"]
    assert (score["complete"]["single"], score["interval"]["single"]) == (356, 433)
    pins = c.pins(
        [
            s.path("service"),
            s.path("result"),
            s.path("seal"),
            large,
            release,
            s.R / "capacity.py",
            c.M / "runtime.py",
            "research/consultation/read.py",
        ]
    )
    p = c.save(
        s.A / "capacity.json",
        dict(
            bindings=pins,
            earlier_writer=writer,
            compact=compact,
            writer_totals=a,
            compact_totals=b,
            original_lower_to_new_ratio={
                k: a[k] / b[k] for k in ("parameters", "file_bytes")
            },
            shared_edition=service["dimensions"],
            identical_layout_state=True,
            requests=512,
            answers=[score["complete"]["single"], score["interval"]["single"]],
            cost=c.cost(t),
        ),
    )
    print(p, a, b)


if __name__ == "__main__":
    run()
