"""Two implementation controls on the largest WikiText vocabulary."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from radial.corpus import fit_tokenizer
from radial.model import Model
from research.sweep import fit, prepare, wikipedia, write


class Control(Model):
    def __init__(self, n, groups, features, prior, width, context, layers, mode, memory):
        super().__init__(n, groups, features, prior, width, context, layers, mode, memory)
        if mode == "adaptive":
            order = np.argsort(-np.asarray(prior), kind="stable")
            self.register_buffer("frequency_rank", torch.from_numpy(np.argsort(order)))

    def flat_lp(self, hidden):
        if self.mode == "adaptive":
            return super().flat_lp(hidden).index_select(-1, self.frequency_rank)
        projected = hidden @ self.up.weight
        scores = self.gain * F.linear(projected, self.emb.weight) + self.bias
        return (self.logprior + self.tilt(scores)).log_softmax(-1)

    def gen_target(self, hidden, target):
        if self.mode == "adaptive":
            ranks = self.frequency_rank[target]
            selected = self.adaptive(hidden.reshape(-1, self.d), ranks.flatten()).output
            return selected.reshape(target.shape).exp()
        return super().gen_target(hidden, target)


def fixtures():
    torch.manual_seed(340)
    n = 1011
    prior = np.random.default_rng(341).integers(1, 1000, n)
    hidden = torch.randn(2, 5, 32, dtype=torch.float64)
    target = torch.randint(n, hidden.shape[:-1])
    errors = {}
    for mode in ("rank", "adaptive"):
        model = Control(n, [], np.empty((n, 0)), prior, 32, 12, 1, mode, True).double()
        if mode == "rank":
            model.gain.data.fill_(1.2)
            expected = Model.flat_lp(model, hidden)
            errors["rank_logp"] = (model.flat_lp(hidden) - expected).abs().max().item()
        else:
            reference = Model.flat_lp(model, hidden).gather(-1, model.frequency_rank[target].unsqueeze(-1))
            errors["adaptive_target"] = (model.gen_target(hidden, target) - reference.squeeze(-1).exp()).abs().max().item()
        errors[mode + "_normalization"] = (model.flat_lp(hidden).exp().sum(-1) - 1).abs().max().item()
    if max(errors.values()) > 1e-12:
        raise ArithmeticError(errors)
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wiki", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    errors = fixtures()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU")
    out = Path("evidence/implementation")
    out.mkdir(exist_ok=True)
    write(out / "fixtures.json", errors)
    raw = wikipedia(args.wiki)
    enc = fit_tokenizer(raw["train"], vocab_size=32768)
    prepared = prepare("wiki32768", raw, enc, out)
    corpus = "wiki32768-corpus.json"
    if (out / corpus).read_bytes() != (Path("evidence/scale") / corpus).read_bytes():
        raise ValueError("Source ledger changed")
    for seed in (101, 202, 303):
        modes = ["rank", "adaptive"]
        random.Random(seed).shuffle(modes)
        for mode in modes:
            path = out / f"wiki32768-{seed}-{mode}.json"
            if path.exists():
                continue
            report = fit("wiki32768", mode, seed, prepared, model_type=Control)
            report["implementation"] = "project hidden first" if mode == "rank" else "frequency-ranked targets"
            write(path, report)
            print(seed, mode, report["endpoints"]["time"]["step"], flush=True)


if __name__ == "__main__":
    main()
