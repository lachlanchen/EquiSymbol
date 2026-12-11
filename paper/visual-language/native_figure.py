"""Draw the independent-backbone development figure from saved outputs and original inputs."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

PAPER = Path(__file__).resolve().parent
EVIDENCE = PAPER.parents[1] / "evidence" / "native-glyph-v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    paths = list((EVIDENCE / "development").glob("*.json"))
    terminal = EVIDENCE / "terminal" / "base-development.json"
    if terminal.exists():
        paths.append(terminal)
    by_step = {}
    for path in paths:
        record = json.loads(path.read_bytes())
        if record["dev_tokens"] != 16384 or record["ocr_n"] != 32:
            raise ValueError("Inconsistent native development sample")
        by_step[record["step"]] = record
    steps = sorted(by_step)
    losses = [by_step[s]["dev_nll_nats"] for s in steps]
    correct = [by_step[s]["ocr_exact"] for s in steps]
    fig = plt.figure(figsize=(7.15, 2.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=[1.5, 1.5, 1.1])
    for col, values, lab, bounds in ((0,losses,"Nats per token",(0,10)),
                                      (1,correct,"Exact readings out of 32",(0,34))):
        ax = fig.add_subplot(grid[:, col])
        ax.plot([s / 1000 for s in steps], values, marker="o", markersize=3, lw=1.5,
                color=["#1a5880", "#18715c"][col])
        ax.set(ylabel=lab, xlabel="Updates (thousands)", ylim=bounds)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", color="#d8d8d8", linewidth=.5)
        ax.tick_params(labelsize=8)
    for i, (folder, label) in enumerate((("desk-first-development", "Familiar typeface"),
                                          ("desk", "Held serif typeface"))):
        path = EVIDENCE / folder
        record = json.loads((path / "reply.json").read_bytes())
        if sha(path / "number.png") != record["picture"]:
            raise ValueError("Browser input changed")
        ax = fig.add_subplot(grid[i, 2])
        with Image.open(path / "number.png") as im:
            ax.imshow(im.convert("L"), cmap="gray", vmin=0, vmax=255)
        ax.set_axis_off()
        ax.set_title(label, fontsize=8, loc="left", pad=1)
        ax.text(0, -.05, f'{record["step"]:,} updates: {record["text"]}',
                fontsize=8, transform=ax.transAxes, va="top")
    fig.savefig(PAPER / "native-development.pdf", metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    macros = {"NativeInitialLoss":f"{losses[0]:.2f}", "NativeLastLoss":f"{losses[-1]:.2f}",
              "NativeLastStep":f"{steps[-1]:,}"}
    lines = [f"{chr(92)}newcommand{{{chr(92)}{key}}}{{{value}}}" for key,value in macros.items()]
    (PAPER / "native-values.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    build()
