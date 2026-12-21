"""Project the two participating optical networks from the original fit."""

from pathlib import Path
import sys
from safetensors.torch import save, load
import torch
import numpy as np
from PIL import Image
from equisymbol.visual_dialogue import chronology as prior, order_paths as p
from research.visual_dialogue import common as c

A = c.BASE / "local-illustrations"
R = Path("research/local_illustrations")
PLAN = "a34345ec97474fa5cfff9c292fb824de7cbe9d69eea16e79d63661f02e6cca99"
NETWORKS = A / "networks.json"


def selected(factory, prefix, tensors):
    state = {
        k.removeprefix(prefix): t for k, t in tensors.items() if k.startswith(prefix)
    }
    net = factory()
    keep = set(net.state_dict())
    extra = sorted(set(state) - keep)
    assert all(name.startswith("merge.") and prefix == "read." for name in extra)
    projected = {k: v for k, v in state.items() if k in keep}
    net.load_state_dict(projected, strict=True)
    return projected, dict(
        discarded=extra,
        parameters=sum(q.numel() for q in net.parameters()),
        state=len(projected),
        elements=sum(q.numel() for q in projected.values()),
    )


def compare(model, tensors):
    old = p.o.Direction().eval().requires_grad_(False)
    old.load_state_dict(
        {k[5:]: v for k, v in tensors.items() if k.startswith("read.")}, strict=True
    )
    rng = np.random.Generator(np.random.PCG64(1200423))
    samples = []
    for n, w, h in ((1, 340, 73), (3, 626, 157), (5, 530, 96)):
        rows = [
            Image.fromarray(
                rng.integers(0, 256, (h - i * 3, w - i * 6), dtype=np.uint8)
            ).convert("RGB")
            for i in range(n)
        ]
        data, wh = p.fovea.grid(rows)
        x = data.float() / 255
        previous = old(x, wh)[2]
        replacement = model(x, wh)
        assert torch.equal(previous, replacement)
        samples.append(
            dict(n=n, width=w, height=h, output=c.digest(previous.numpy().tobytes()))
        )
    return samples


def main(protocol):
    assert protocol == PLAN
    c.check(A / "protocol.md", PLAN)
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 8 << 30
    torch.set_num_threads(1)
    idx = c.read(prior.INDEX, prior.CAPTIONS)
    state = load(c.check(prior.PREFIX, idx["weights"]).read_bytes())
    result = {}
    for key, head, factory in [
        ("caption", "page.", p.o.Caption),
        ("direction", "read.", p.Direction),
    ]:
        target = p.ROOT / (key + ".safetensors")
        weights, data = selected(factory, head, state)
        raw = save(weights)
        if target.exists():
            c.check(target, c.digest(raw))
        else:
            c.install(target, lambda f: f.write(raw))
        network = p.load_model(factory, target, c.digest(raw))
        assert all(torch.equal(network.state_dict()[k], v) for k, v in weights.items())
        if key == "direction":
            data["parity"] = compare(network, state)
        result[key] = dict(**data, bytes=len(raw), sha256=c.sha(target))
    files = c.pins(
        [
            A / "protocol.md",
            R / "portable.py",
            prior.INDEX.relative_to(p.volume.BASE),
            c.M / "order_paths.py",
            c.M / "visual_order.py",
        ]
    )
    pin = c.save(
        NETWORKS,
        dict(
            stage="networks",
            bindings=files,
            source=idx["weights"],
            networks=result,
            cost=c.cost(t),
        ),
    )
    print("networks", pin, result, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
