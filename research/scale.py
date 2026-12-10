"""Two larger vocabulary sizes under the registered head comparison."""
import argparse
import random
from pathlib import Path

import torch
from radial.corpus import fit_tokenizer
from research.sweep import fit, prepare, wikipedia, write


def main():
    p=argparse.ArgumentParser()
    p.add_argument("wikidir",type=Path)
    args=p.parse_args()
    if torch.cuda.device_count()!=1:raise RuntimeError("Expose one GPU")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    output=Path("evidence/scale")
    output.mkdir(exist_ok=True)
    docs=wikipedia(args.wikidir)
    for size in (8192,32768):
        name=f"wiki{size}"
        enc=fit_tokenizer(docs["train"],vocab_size=size)
        if enc.get_vocab_size()!=size:raise ValueError("Unexpected tokenizer size")
        prepared=prepare(name,docs,enc,output)
        for seed in (101,202,303):
            arms=["radial","flat","rank","adaptive"]
            random.Random(seed).shuffle(arms)
            for arm in arms:
                path=output/f"{name}-{seed}-{arm}.json"
                if path.exists():continue
                result=fit(name,arm,seed,prepared)
                write(path,result)
                print(name,seed,arm,result["endpoints"]["time"]["step"],flush=True)
        del prepared
        torch.cuda.empty_cache()


if __name__=="__main__":main()
