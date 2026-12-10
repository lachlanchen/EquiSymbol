"""Generate English stories on a CPU from either published EquiSymbol checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from radial.story import StoryLM, generate
from radial.story_common import CommonExitLM
from research.chat_assets import checksum
from research.story.data import Codec


def load(folder):
    manifest=json.loads((folder/"release.json").read_text())
    for name,digest in manifest["files"].items():
        if checksum(folder/name)!=digest:
            raise ValueError("Weight or vocabulary digest mismatch")
    config=json.loads((folder/"codec.json").read_text())
    arm=manifest["arm"]
    if arm=="common-exit":
        model=CommonExitLM(config["layout"])
    elif arm in ("tenfold","tenfold-flat"):
        from radial.tenfold import TenfoldLM
        model=TenfoldLM(config["layout"],arm)
    elif arm=="capacity-flat":
        from radial.story_capacity import CapacityFlat
        model=CapacityFlat(config["layout"])
    else:
        model=StoryLM(config["layout"],arm)
    model.load_state_dict(load_file(str(folder/"story.safetensors")))
    return model.eval(),Codec(config["words"])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prompt")
    cli.add_argument("--model",type=Path,default=Path("docs/model"))
    cli.add_argument("--seed",type=int,default=23)
    cli.add_argument("--max-tokens",type=int,default=100)
    cli.add_argument("--temperature",type=float,default=.8)
    cli.add_argument("--decoder", choices=("auto", "full", "cached"), default="auto",
                     help="Reuse attention keys and values for the full-size common-exit model")
    a=cli.parse_args()
    if a.max_tokens<=0 or a.temperature<=0:
        cli.error("temperature and max-tokens must be positive")
    torch.set_num_threads(2)
    model,codec=load(a.model)
    supported = model.arm == "common-exit" and model.pos.weight.device.type == "cpu"
    if a.decoder == "cached" and not supported:
        cli.error("The cached decoder requires the full-size common-exit CPU model")
    decoder = generate
    if supported and a.decoder != "full":
        from radial.story_cache import generate_cached
        decoder = generate_cached
    continuation=decoder(model,codec,a.prompt,a.seed,a.max_tokens,a.temperature)
    print(a.prompt+continuation["text"])


if __name__=="__main__":
    main()
