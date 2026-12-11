"""Run a free question with the learned page-evidence adapter on the local backbone."""
import argparse
import json
from pathlib import Path
from PIL import Image

from radial.vision_evidence import EvidenceChat
from radial.vision_evidence_serving import ACTIVE, CONFIG, config_path
from radial.vision_chat import PROMOTED


def main():
    p=argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--image",type=Path)
    p.add_argument("--configuration",type=Path,help="Explicit coefficient file for an experimental or earlier model")
    p.add_argument("--parent",type=Path,default=PROMOTED)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--max-tokens",type=int,default=160)
    args=p.parse_args()
    image=None
    if args.image:
        with Image.open(args.image) as im:
            image=im.convert("RGB")
    import torch
    torch.set_num_threads(2)
    config=args.configuration or (config_path(json.loads(ACTIVE.read_text())) if ACTIVE.exists() else CONFIG)
    value=EvidenceChat(args.device,args.parent,config).answer(args.question,image,args.max_tokens)
    print(json.dumps(value,ensure_ascii=False))


if __name__=="__main__":
    main()
