"""Single-device, matched-window comparison of the v3 count/copy language models."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import save_file

from .corpus import DIGEST, documents, fit_tokenizer
from .model import Model, SparseCounts

SEED = 341
WIDTH, LENGTH, LAYERS, BATCH = 96, 96, 3, 24


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class Positions:
    def __init__(self, docs, memories, device):
        columns, starts, windows = [], [], []
        offset = 0
        for k, a in enumerate(docs):
            x, y = a[:-1], a[1:]
            first, second = memories[k % len(memories)]
            ctx = np.r_[-1, x[:-1] * first.n + x[1:]]
            c1, n1 = first.query(x, y)
            c2, n2 = second.query(ctx, y)
            columns.append((x, y, np.stack([c1, c2], -1), np.stack([n1, n2], -1)))
            if len(x) >= LENGTH:
                starts.append(np.arange(offset, offset + len(x) - LENGTH + 1))
            windows.extend((offset+j, min(LENGTH, len(x)-j), k) for j in range(0, len(x), LENGTH))
            offset += len(x)
        self.columns = [torch.from_numpy(np.concatenate(parts)).to(device) for parts in zip(*columns)]
        self.starts = torch.from_numpy(np.concatenate(starts) if starts else np.empty(0,dtype=np.int64)).to(device)
        self.windows = windows
        self.ar = torch.arange(LENGTH, device=device)

    def get(self, start, lengths=None):
        pos = self.ar if lengths is None else torch.minimum(self.ar, lengths[:, None]-1)
        x, y, count, total = (col[start[:, None]+pos] for col in self.columns)
        count[:, 0, 1] = 0
        total[:, 0, 1] = 0
        return x, y, count, total


@torch.inference_mode()
def evaluate(model, split):
    model.eval()
    totals = {}
    for i in range(0, len(split.windows), BATCH):
        ws = split.windows[i:i+BATCH]
        starts, lengths, ids = zip(*ws)
        lengths = torch.tensor(lengths, device=split.ar.device)
        batch = split.get(torch.tensor(starts, device=split.ar.device), lengths)
        nll = -model.logp(*batch)
        loss = (nll * (split.ar < lengths[:, None])).double().sum(-1).tolist()
        for (_, n, idx), value in zip(ws, loss):
            row = totals.setdefault(idx, [0, 0.])
            row[0] += n
            row[1] += value
    n = sum(v[0] for v in totals.values())
    avg = sum(v[1] for v in totals.values())/n
    return dict(tokens=n, nll=avg, perplexity=math.exp(avg), documents=list(totals.values()))


def run(archive, out, steps, modes=("radial","flat"), evidence=Path("evidence")):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    out.mkdir(parents=True, exist_ok=True)
    docs = documents(archive)
    enc = fit_tokenizer(docs["train"])
    enc.save(str(out/"tokenizer.json"))
    boundary = enc.get_vocab_size()
    size = boundary + 1
    ids, manifest = {}, {}
    for split, rows in docs.items():
        ids[split], manifest[split] = [], []
        for name, digest, text in rows:
            seq = enc.encode(text).ids
            if enc.decode(seq) != text:
                raise ValueError(f"Tokenizer changed {name}")
            ids[split].append(np.asarray([boundary, *seq, boundary], np.int64))
            manifest[split].append(dict(path=name, sha256=digest, tokens=len(seq)+1))
    evidence.mkdir(parents=True,exist_ok=True)
    dump(evidence/"documents.json", manifest)
    tr = ids["train"]
    def memories(rows):
        return [SparseCounts.fit(rows, size, order) for order in (1, 2)]
    full = memories(tr)
    for i, table in enumerate(full, 1):
        table.save(out/f"memory{i}.npz")
    opposite_folds = [memories(tr[1::2]), memories(tr[::2])]
    data = {s: Positions(rows, opposite_folds if s=="train" else [full], device) for s, rows in ids.items()}
    counts = np.bincount(np.concatenate(tr), minlength=size) + 1
    ranked = np.argsort(-counts, kind="stable").tolist()
    groups = [[v] for v in ranked[:32]] + [ranked[i:i+32] for i in range(32,size,32)]
    config = dict(size=size, groups=groups, prior=counts.tolist(), width=WIDTH,
                  context=LENGTH, layers=LAYERS, boundary=boundary, format=1)
    dump(out/"config.json",config)
    report = dict(seed=SEED,steps_per_arm=steps,batch=BATCH,context=LENGTH,
                  positions_per_arm=steps*BATCH*LENGTH,corpus_sha256=DIGEST,
                  gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
                  splits={s:{"files":len(rs),"positions":sum(len(a)-1 for a in rs)} for s,rs in ids.items()},
                  runs={})
    for mode in modes:
        torch.manual_seed(SEED)
        model = Model(size,groups,np.empty((size,0),np.float32),counts,WIDTH,LENGTH,LAYERS,mode,True).to(device)
        rng = torch.Generator(device=device).manual_seed(SEED+1)
        opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        initial = evaluate(model,data["valid"])
        model.train()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        losses = []
        for step in range(steps):
            index = torch.randint(len(data["train"].starts),(BATCH,),device=device,generator=rng)
            batch = data["train"].get(data["train"].starts[index])
            lr = .002 * min((step+1)/40, 1.) * (.15+.85*(1+math.cos(math.pi*step/steps))/2)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss = -model.logp(*batch).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if (step+1)%250==0 or step+1==steps:
                losses.append([step+1,loss.item()])
                print(mode, *losses[-1],flush=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter()-start
        valid, test = (evaluate(model,data[s]) for s in ("valid","test"))
        if mode=="radial" or modes==("flat",):
            name = "weights.safetensors" if mode=="radial" else "flat.safetensors"
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(out/name))
        report["runs"][mode] = dict(parameters=sum(p.numel() for p in model.parameters()),training_seconds=seconds,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(), checkpoints=losses,initial_validation=initial,
                 validation=valid,test=test)
        dump(evidence/"gpu.json",report)
        print(mode,"held-out perplexity",test["perplexity"],flush=True)
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.name in {"weights.safetensors","config.json","tokenizer.json","memory1.npz","memory2.npz"}}
    dump(out/"sha256.json",hashes)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--out",type=Path,default=Path("model"))
    parser.add_argument("--steps",type=int,default=1500)
    parser.add_argument("--flat-control-only",action="store_true")
    args=parser.parse_args()
    if args.flat_control_only:
        if args.out.resolve()==Path("model").resolve():parser.error("Use a separate --out for the flat control")
        run(args.archive,args.out,args.steps,("flat",),args.out/"evidence")
    else:
        run(args.archive,args.out,args.steps)
