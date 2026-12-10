"""Verify first-line suggestions through the released loopback API."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch
from safetensors.torch import load_file

from radial.corpus import documents
from radial.model import Model
from radial.runtime import Reader


def syntax(executable, operation, items):
    run = subprocess.run([executable, "-I", str(Path(__file__).with_name("line_syntax.py")), operation],
                         input=json.dumps(items), capture_output=True, text=True, check=True)
    return json.loads(run.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("flat", type=Path)
    ap.add_argument("--python312", default="python3.12")
    ap.add_argument("--service", default="http://127.0.0.1:8178")
    args = ap.parse_args()
    torch.set_num_threads(1)
    docs = documents(args.archive)["test"]
    selected = syntax(args.python312, "select", [(name, text) for name, _, text in docs])
    flat = Reader()
    radial_hash = flat.release
    cfg = json.loads((args.flat/"config.json").read_text())
    flat.model = Model(cfg["size"], cfg["groups"], np.empty((cfg["size"],0),np.float32),
                       cfg["prior"], cfg["width"], cfg["context"], cfg["layers"], "flat", True)
    weights = args.flat/"flat.safetensors"
    flat.release = hashlib.sha256(weights.read_bytes()).hexdigest()
    flat.model.load_state_dict(load_file(str(weights)))
    flat.model.eval()
    rows = []
    for (name, source, text), item in zip(docs, selected):
        if item is None:
            rows.append(dict(name=name, source=source, eligible=False))
            continue
        rank, number, indent = item
        lines = text.splitlines(keepends=True)
        prefix = "".join(lines[:number-1]) + indent
        prompt = prefix.encode()[-8192:].decode(errors="ignore")
        request = dict(prompt=prompt, seed=341, max_new_tokens=32)
        http = Request(args.service + "/v1/completions", data=json.dumps(request).encode(),
                       headers={"Content-Type":"application/json"})
        with urlopen(http, timeout=30) as response:
            actual = json.load(response)
        if actual["model_sha256"] != radial_hash:
            raise ValueError("Unexpected deployed checkpoint")
        target = lines[number-1][len(indent):].rstrip()
        endings = [actual["text"], flat.complete(prompt, 32, 341)["text"], "pass"]
        arms, replaced = {}, []
        for mode, ending in zip(("radial", "flat", "pass"), endings):
            line = ending.partition("\n")[0].rstrip()
            meaningful = bool(line.strip()) and not line.lstrip().startswith("#")
            arms[mode] = dict(first_line=line, exact=line==target, meaningful=meaningful,
                              reached_newline="\n" in ending)
            replaced.append("".join([*lines[:number-1], indent + line + "\n", *lines[number:]]))
        for arm, valid in zip(arms.values(), syntax(args.python312, "compile", replaced)):
            arm["compiles"] = valid and arm["meaningful"]
        rows.append(dict(name=name, source=source, eligible=True, line=number, rank=rank,
                         prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), target=target, arms=arms))
    counts = {mode:{stat:sum(r["arms"][mode][stat] for r in rows if r["eligible"])
              for stat in ("exact","meaningful","compiles")} for mode in ("radial","flat","pass")}
    out = dict(eligible=sum(r["eligible"] for r in rows), total=len(rows), summary=counts,
               weights={"radial":radial_hash,"flat":flat.release}, rows=rows)
    Path("evidence/completion.json").write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n")
    print(out["eligible"], counts)


if __name__ == "__main__":
    main()
