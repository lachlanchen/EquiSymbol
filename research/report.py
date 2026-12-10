"""Regenerate the manuscript tables and scaling figure from saved document losses."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
ARMS = {"radial": "Radial", "flat": "Tied flat", "rank": "Rank eight", "adaptive": "Adaptive",
        "shuffled": "Random tail groups", "radial_nomem": "Radial without counts",
        "flat_nomem": "Tied flat without counts"}
DOMAINS = {"python": "CPython 2K", "wiki": "WikiText 2K", "wiki8192": "WikiText 8K", "wiki32768": "WikiText 32K"}


def read(path):
    return json.loads((ROOT / path).read_text())


def save_table(name, rows):
    out = [" & ".join(str(cell) for cell in row) + r" \\" for row in rows]
    macro = Path(name).stem + "rows"
    (PAPER / name).write_text("\\newcommand{\\" + macro + "}{%\n" + "\n".join(out) + "%\n}\n")


def paired(diff, sizes):
    """Paired document bootstrap after averaging same-seed differences."""
    idx = np.random.default_rng(341).integers(len(sizes), size=(10000, len(sizes)))
    estimates = diff[idx].sum(1) / sizes[idx].sum(1)
    return [float(diff.sum() / sizes.sum()), *np.quantile(estimates, [.025, .975]).tolist()]


def main():
    study = read("evidence/study.json")
    transfer = read("evidence/transfer-controls.json")["results"]
    rows = []
    for arm, label in ARMS.items():
        scores = [study[d]["endpoints"][e]["arms"][arm]["mean"] for d in ("python", "wiki") for e in ("updates", "time")]
        rows.append([label, *(f"{v:.3f}" for v in scores)])
    save_table("small.tex", rows)

    rows = []
    for domain, label in DOMAINS.items():
        for ep in ("updates", "time"):
            v = study[domain]["endpoints"][ep]["paired"]["radial-flat"]
            mean = v["mean"]
            low, high = v["ci95"]
            rows.append([label, "Updates" if ep == "updates" else "Time", f"{mean:+.3f}",
                         f"[{low:+.3f}, {high:+.3f}]", ", ".join(f"{s:+.3f}" for s in v["seed_differences"])])
    save_table("paired.tex", rows)

    rows = []
    for control in ("radial", "flat", "unigram"):
        for domain in ("go", "wiki"):
            a = transfer[control][domain]["summary"]
            scores = [a["bpb"][k] for k in ("base", "cache1", "cache2", "uniform", "adaptive", "protected")]
            rows.append([control.capitalize(), "Go" if domain == "go" else "Wiki", *(f"{v:.3f}" for v in scores)])
    save_table("transfer.tex", rows)

    sizes = np.array([r[2] for r in read("evidence/scale/wiki32768-corpus.json")["splits"]["test"]])
    impl = {}
    rows = []
    for label, folder, arm in (("Radial", "scale", "radial"), ("Tied flat", "scale", "flat"),
        ("Rank eight, expanded", "scale", "rank"), ("Rank eight, projected", "implementation", "rank"),
        ("Adaptive, native IDs", "scale", "adaptive"), ("Adaptive, frequency IDs", "implementation", "adaptive")):
        runs = [read(f"evidence/{folder}/wiki32768-{seed}-{arm}.json") for seed in (101, 202, 303)]
        stats = {}
        for ep in ("updates", "time"):
            ends = [r["endpoints"][ep] for r in runs]
            bits = np.array([[line[1] for line in e["test"]["documents"]] for e in ends]) / np.log(2)
            stats[ep] = {"bits_per_byte": (bits.sum(1) / sizes.sum()).tolist(), "mean": float(bits.sum(1).mean() / sizes.sum()),
                         "mean_training_rate": float(np.mean([2304 * e["step"] / e["seconds"] for e in ends])),
                         "peak_mib": float(max(e["peak_bytes"] for e in ends) / 2**20)}
            if label == "Radial":
                if ep == "updates":
                    radial_docs = {}
                radial_docs[ep] = bits
            stats[ep]["radial_minus_this"] = paired((radial_docs[ep] - bits).mean(0), sizes)
        impl[label] = stats
        rows.append([label, f"{runs[0]['parameters']:,}", f"{stats['updates']['mean']:.3f}",
                     f"{stats['time']['mean']:.3f}", f"{stats['updates']['mean_training_rate']/1000:.0f}",
                     f"{stats['updates']['peak_mib']:.0f}"])
    save_table("large.tex", rows)
    (ROOT / "evidence/implementation-summary.json").write_text(json.dumps(impl, indent=2) + "\n")

    colors = ("#007d70", "#2c496c", "#ae562b", "#76548f")
    markers = ("o", "s", "^", "D")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.05), layout="constrained")
    x = np.arange(3)
    domains = ("wiki", "wiki8192", "wiki32768")
    for (arm, name), color, marker in zip(list(ARMS.items())[:4], colors, markers):
        values = [study[d]["endpoints"]["time"]["arms"][arm]["mean"] for d in domains]
        rates = [np.mean(study[d]["endpoints"]["updates"]["arms"][arm]["train_tokens_per_second"]) / 1000 for d in domains]
        for ax, data in zip(axes, (values, rates)):
            ax.plot(x, data, lw=1.7, marker=marker, ms=5, label=name, color=color)
    for ax in axes:
        ax.set_xticks(x, ["2,048", "8,192", "32,768"])
        ax.set_xlabel("BPE vocabulary size")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y", color="#d8dedc", lw=.7)
    axes[0].set_ylabel("Test bits per UTF-8 byte")
    axes[1].set_ylabel("Training tokens/s (thousands)")
    axes[0].set_title("Equal training time", loc="left")
    axes[1].set_title("First 1,000 updates", loc="left")
    axes[1].legend(loc="lower left", fontsize=8, frameon=False)
    fig.savefig(PAPER / "scaling.pdf", metadata={"Creator": "Radial Spaces Learning", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
